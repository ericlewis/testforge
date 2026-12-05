"""End-to-end compatibility, contract, and dry-run tests for Track 4 `qwen4_35b_a3b_50k` KD recipes."""

from __future__ import annotations

import base64
import copy
import gzip
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from generate_qwen4_kd_pack import QWEN4_KD_PARQUET_SCHEMA, write_parquet_atomic  # noqa: E402
from testforge.eval.eval_firewall import EvalFirewallIndex, bytes_sha256, file_sha256, text_fingerprint  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2, HerbEmbeddingGemma2Config  # noqa: E402
from testforge.training.losses import logit_distillation_loss  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    ARM2G_OMNI_BASELINES,
    HERB150M_PROD_BASELINES,
    build_holdout_identity_probe,
    estimate_single_gpu_vast_cost,
    load_qwen4_kd_parquet_rows,
    load_replay_parquet_rows,
    resolve_configured_holdout_specs,
    validate_qwen4_50k_recipe,
)
from testforge.training.train_from_scratch import (  # noqa: E402
    collate_tree_batch,
    parse_tern_parquet_row,
    pretokenize_examples,
)
from train_eg2_text_kd import (  # noqa: E402
    build_length_bucketed_batches,
    compute_text_kd_step_loss,
    configure_eg2_text_only_trainable,
    load_english_text_kd_corpus,
    main as eg2_text_main,
)
from train_embeddinggemma2_omni import (  # noqa: E402
    _SyntheticMultimodalProcessor,
    _build_tiny_eg2_config,
    _compute_contrastive_vision_loss,
    _compute_decision_batch_loss,
    _open_vision_images,
    build_arg_parser as build_eg2_omni_arg_parser,
    load_qwen4_text_kd_items,
    load_qwen4_vqa_vision_items,
    main as eg2_omni_main,
)
from train_herb150m_qwen4_kd import (  # noqa: E402
    build_arg_parser as build_herb150m_arg_parser,
    main as herb150m_kd_main,
)
from train_omni_v3_wave2 import normalize_wave2_record  # noqa: E402

RECIPE_YAML_PATH = _REPO_ROOT / "configs" / "recipes" / "qwen4_50k_kd_wave1.yaml"
PLAYBOOK_DOC_PATH = _REPO_ROOT / "docs" / "QWEN4_50K_KD_RECIPES.md"


class _DummyByteTokenizer:
    pad_token_id = 0
    sep_token_id = 15
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids = [20 + (b % 200) for b in text.encode("utf-8")[:1024]]
        return ids or [20]


def _make_png_bytes(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=rgb).save(buf, format="PNG")
    return buf.getvalue()


def _make_tiny_eg2() -> tuple[HerbEmbeddingGemma2, _SyntheticMultimodalProcessor]:
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
    )
    return HerbEmbeddingGemma2(backbone, cfg), _SyntheticMultimodalProcessor(hf_cfg)


def _write_qwen4_text_parquet(path: Path) -> Path:
    highk_crit = {f"opt_{i}": f"Candidate description {i}" for i in range(24)}
    highk_gold = {f"opt_{i}": (1.0 if i == 3 else 0.0) for i in range(24)}
    # Disagreement (`opt_5` top teacher vs `opt_3` gold) + teacher_logits=None + cot_trace
    highk_tp = {f"opt_{i}": (0.72 if i == 5 else 0.28 / 23.0) for i in range(24)}

    rows = [
        {
            "id": "q4_noul_0",
            "source_family": "enterprise_noul",
            "source": "unit_test",
            "workflow": "policy_check",
            "triplet_id": "t_1",
            "state": json.dumps({"status": "approved", "amount": 42}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Does the state indicate approval?",
                        "criteria": {"false": "Not approved", "true": "Approved"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}, "label": "true"}}),
            "teacher_probs": json.dumps({"q0": {"true": 0.91, "false": 0.09}}),
            "teacher_logits": json.dumps({"q0": {"true": -0.094, "false": -2.408}}),
            "target_models": "herb-150m,eg2-omni-vqa",
            "modality": "text",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.998,
            "cot_trace": "",
            "teacher_agrees_with_gold": True,
            "question_type": "noul",
            "num_options": 2,
            "image_bytes": None,
            "image_sha256": None,
            "infonce_caption": None,
        },
        {
            "id": "q4_score_1",
            "source_family": "priority_score",
            "source": "unit_test",
            "workflow": "triage",
            "triplet_id": "",
            "state": json.dumps({"latency_ms": 950}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "score",
                        "instructions": "Rate severity 0..3.",
                        "criteria": {"0": "Low", "1": "Moderate", "2": "High", "3": "Critical"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "score", "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0, "3": 0.0}, "label": "2"}}),
            "teacher_probs": json.dumps({"q0": {"0": 0.02, "1": 0.13, "2": 0.70, "3": 0.15}}),
            "teacher_logits": json.dumps({"q0": {"0": -3.91, "1": -2.04, "2": -0.36, "3": -1.90}}),
            "target_models": "herb-150m,eg2-omni-vqa",
            "modality": "text",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.992,
            "cot_trace": "",
            "teacher_agrees_with_gold": True,
            "question_type": "score",
            "num_options": 4,
            "image_bytes": None,
            "image_sha256": None,
            "infonce_caption": None,
        },
        {
            "id": "q4_highk_cot_2",
            "source_family": "mmlu_pro",
            "source": "unit_test",
            "workflow": "reasoning_highk",
            "triplet_id": "",
            "state": json.dumps({"context": "Algebra problem about primes."}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Select the matching option.",
                        "criteria": highk_crit,
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "choice", "probabilities": highk_gold, "label": "opt_3"}}),
            "teacher_probs": json.dumps({"q0": highk_tp}),
            "teacher_logits": None,  # Exact brief_cot hard/smoothed fallback shape
            "target_models": "herb-150m,eg2-omni-vqa",
            "modality": "text",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "brief_cot",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 1.0,
            "cot_trace": "COT_SECRET_TRACE_STEP: eliminate candidates cleanly.",
            "teacher_agrees_with_gold": False,
            "question_type": "choice",
            "num_options": 24,
            "image_bytes": None,
            "image_sha256": None,
            "infonce_caption": None,
        },
    ]
    write_parquet_atomic(rows, path)
    return path


def _write_highk_120_replay_parquet(path: Path) -> Path:
    crit_120 = {f"intent_{i}": f"Intent route number {i}" for i in range(120)}
    gold_120 = {f"intent_{i}": (1.0 if i == 42 else 0.0) for i in range(120)}
    logits_120 = {f"intent_{i}": (2.5 if i == 42 else -3.0) for i in range(120)}
    probs_120 = {f"intent_{i}": (0.90 if i == 42 else 0.10 / 119.0) for i in range(120)}
    row = {
        "id": "highk_120_replay_0",
        "source_family": "highk_intent_replay",
        "source": "replay_unit",
        "workflow": "intent_120",
        "triplet_id": "",
        "state": json.dumps({"utterance": "Please update my billing address."}),
        "questions": json.dumps(
            {
                "q0": {
                    "type": "choice",
                    "instructions": "Classify the user intent.",
                    "criteria": crit_120,
                }
            }
        ),
        "gold": json.dumps({"q0": {"type": "choice", "probabilities": gold_120, "label": "intent_42"}}),
        "teacher_probs": json.dumps({"q0": probs_120}),
        "teacher_logits": json.dumps({"q0": logits_120}),
        "target_models": "herb-150m",
        "modality": "text",
        "split": "train",
        "license": "apache-2.0",
        "license_tier": "commercial_clean",
        "kd_mode": "1tok_logprob",
        "teacher_model": "Qwen4-35B-A3B",
        "valid_mass": 0.999,
        "cot_trace": "",
        "teacher_agrees_with_gold": True,
        "question_type": "choice",
        "num_options": 120,
        "image_bytes": None,
        "image_sha256": None,
        "infonce_caption": None,
    }
    write_parquet_atomic([row], path)
    return path


def _write_qwen4_vqa_parquet(path: Path) -> Path:
    png_a = _make_png_bytes((220, 40, 40))
    png_b = _make_png_bytes((40, 200, 40))
    rows = [
        {
            "id": "vqa_choice_0",
            "source_family": "real_vision_vqa",
            "source": "chartqa_train",
            "workflow": "vqa_mcq",
            "triplet_id": "",
            "state": json.dumps({"image": "<image>"}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Which color dominates the bar chart?",
                        "criteria": {"red": "Red bar", "blue": "Blue bar", "green": "Green bar"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "choice", "probabilities": {"red": 1.0, "blue": 0.0, "green": 0.0}, "label": "red"}}),
            "teacher_probs": json.dumps({"q0": {"red": 0.88, "blue": 0.07, "green": 0.05}}),
            "teacher_logits": json.dumps({"q0": {"red": -0.128, "blue": -2.659, "green": -2.996}}),
            "target_models": "herb-150m,eg2-omni-vqa",
            "modality": "vision",
            "split": "train",
            "license": "cc-by-4.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.996,
            "cot_trace": "VQA_COT_WITHHELD_TRACE",
            "teacher_agrees_with_gold": True,
            "question_type": "choice",
            "num_options": 3,
            "image_bytes": png_a,
            "image_sha256": bytes_sha256(png_a),
            "infonce_caption": "Red bar chart graphic",
        },
        {
            "id": "vqa_noul_1",
            "source_family": "real_vision_vqa",
            "source": "gqa_train",
            "workflow": "binary_noul",
            "triplet_id": "",
            "state": json.dumps({"image": "<image>"}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Is the panel predominantly green?",
                        "criteria": {"false": "Not green", "true": "Green"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}, "label": "true"}}),
            "teacher_probs": json.dumps({"q0": {"true": 0.94, "false": 0.06}}),
            "teacher_logits": json.dumps({"q0": {"true": -0.062, "false": -2.813}}),
            "target_models": "herb-150m,eg2-omni-vqa",
            "modality": "vision",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.999,
            "cot_trace": "",
            "teacher_agrees_with_gold": True,
            "question_type": "noul",
            "num_options": 2,
            "image_bytes": png_b,
            "image_sha256": bytes_sha256(png_b),
            "infonce_caption": "Bright green solid square",
        },
    ]
    write_parquet_atomic(rows, path)
    return path


def test_qwen4_50k_recipe_yaml_valid_zero_delisted_and_cost_parity() -> None:
    recipe = yaml.safe_load(RECIPE_YAML_PATH.read_text(encoding="utf-8"))
    assert validate_qwen4_50k_recipe(recipe) == []

    # Reject delisted model strings or unsafe cot_trace / nonzero vision_cal overrides
    bad = copy.deepcopy(recipe)
    bad["tracks"]["herb_150m_text_highk_reasoning"]["notes"] = "compare vs herb-380m"
    assert any("delisted model references forbidden" in err for err in validate_qwen4_50k_recipe(bad))

    bad_cot = copy.deepcopy(recipe)
    bad_cot["teacher_pack"]["brief_cot_policy"]["forbid_cot_trace_in_student_input"] = False
    assert "forbid_cot_trace_in_student_input" in " ".join(validate_qwen4_50k_recipe(bad_cot))

    bad_cal = copy.deepcopy(recipe)
    bad_cal["tracks"]["eg2_omni_arm2g_vqa_multi_image"]["modality_aware_calibration"]["audio_cal_a"] = [0.2, 0.0, 0.0]
    assert "audio_cal_a must stay [0,0,0]" in " ".join(validate_qwen4_50k_recipe(bad_cal))

    # Doc must stay completely free of delisted model comparisons
    doc_txt = PLAYBOOK_DOC_PATH.read_text(encoding="utf-8")
    assert "herb-380m" not in doc_txt.lower()
    assert str(HERB150M_PROD_BASELINES["official_di03_o1"]) in doc_txt
    assert str(HERB150M_PROD_BASELINES["fixed1k_di03_o1"]) in doc_txt
    assert f"{ARM2G_OMNI_BASELINES['photo_box_gated_acc50'] * 100:.2f}%" in doc_txt
    assert f"{ARM2G_OMNI_BASELINES['audio_sealed_real_acc'] * 100:.2f}%" in doc_txt
    assert f"{ARM2G_OMNI_BASELINES['multi_image_box_raw_acc50'] * 100:.2f}%" in doc_txt
    assert f"{ARM2G_OMNI_BASELINES['realworld_vqa_real_acc'] * 100:.2f}%" in doc_txt

    est = estimate_single_gpu_vast_cost()
    est_l40 = estimate_single_gpu_vast_cost(omni_gpu_tier="l40s_1x")
    assert recipe["single_gpu_vast_estimates"]["herb_150m_recommended"]["estimated_cost_usd"] == est["herb_150m_run"]["estimated_cost_usd"]
    assert recipe["single_gpu_vast_estimates"]["eg2_omni_recommended"]["estimated_cost_usd"] == est["eg2_omni_arm2g_run"]["estimated_cost_usd"]
    assert recipe["single_gpu_vast_estimates"]["eg2_omni_budget_alt"]["estimated_cost_usd"] == est_l40["eg2_omni_arm2g_run"]["estimated_cost_usd"]


def test_herb150m_qwen4_parquet_to_lwf_batch_with_120way_and_wclip(tmp_path: Path) -> None:
    text_pq = _write_qwen4_text_parquet(tmp_path / "qwen4_text.parquet")
    hk_pq = _write_highk_120_replay_parquet(tmp_path / "highk_120.parquet")

    rows, stats = load_qwen4_kd_parquet_rows([text_pq, hk_pq], modality="text")
    assert stats["admitted"] == 4
    assert stats["cot_traces_withheld_from_student_prompt"] == 1
    assert stats["probs_only_fallback"] == 1
    assert stats["with_teacher_logits"] == 3
    assert stats["max_num_options"] == 120

    examples = []
    for raw in rows:
        assert raw["cot_trace"] == ""
        parsed, quar = parse_tern_parquet_row(raw, render_format="lean_start")
        assert quar == 0
        for ex in parsed:
            assert "COT_SECRET_TRACE_STEP" not in ex["state_text"]
            assert "COT_SECRET_TRACE_STEP" not in ex["question"].prompt
        examples.extend(parsed)
    assert len(examples) == 4
    # noul alignment: index 0 false, index 1 true; teacher_probs [0.09, 0.91]
    noul_ex = next(ex for ex in examples if ex["question"].kind == "noul")
    assert [o.id for o in noul_ex["question"].options] == ["false", "true"]
    assert noul_ex["teacher_probs"] == pytest.approx([0.09, 0.91], rel=1e-4)

    tok = _DummyByteTokenizer()
    pt, vis_stats = pretokenize_examples(
        examples,
        tok,
        max_seq_len=16384,
        pad_token_id=0,
        sep_token_id=15,
        bos_token_id=2,
        render_format="lean_start",
        layout="state_first",
        permute_choice_options=False,
    )
    assert vis_stats["skipped_qo_exceeds_max_seq_len"] == 0
    batch = collate_tree_batch(pt, local_window_radius=128, pad_token_id=0, option_pad_multiple=4, device=torch.device("cpu"))
    assert int(batch["targets"].shape[0]) == 4
    assert int(batch["targets"].shape[1]) == 120
    assert batch["has_teacher_probs"].tolist() == [True, True, True, True]
    assert batch["has_teacher_logits"].tolist() == [True, True, False, True]

    q_logits = torch.randn((4, 120), dtype=torch.float32, requires_grad=True)
    loss, lstats = logit_distillation_loss(
        q_logits,
        batch["targets"],
        batch["opt_valid"],
        batch["q_types"],
        batch["q_num_opts"],
        teacher_probs=batch["teacher_probs"],
        has_teacher_probs=batch["has_teacher_probs"],
        teacher_logits=batch["teacher_logits"],
        has_teacher_logits=batch["has_teacher_logits"],
        mode="temp_kl",
        alpha_kd=0.75,
        tau=1.6,
        use_wclip=True,
        reduction="mean",
    )
    assert torch.isfinite(loss)
    assert lstats["wclip_triggered_frac"] > 0.0
    loss.backward()
    assert q_logits.grad is not None and torch.isfinite(q_logits.grad).all()


def test_eg2_text_kd_consumes_qwen4_parquet_with_wclip(tmp_path: Path) -> None:
    text_pq = _write_qwen4_text_parquet(tmp_path / "qwen4_text.parquet")
    hk_pq = _write_highk_120_replay_parquet(tmp_path / "highk_120.parquet")

    items, counts = load_english_text_kd_corpus(
        None,
        rng=random.Random(11),
        rank=0,
        world_size=1,
        kd_parquets=[text_pq, hk_pq],
    )
    assert counts["qwen4_kd"] == 4
    assert any("teacher_logits_map" in it for it in items)

    model, proc = _make_tiny_eg2()
    configure_eg2_text_only_trainable(model)
    batches = build_length_bucketed_batches(items, rng=random.Random(11), short_bs=4, med_bs=4, long_bs=4, max_batch_tokens=8192, max_seq_len=2048)
    assert batches
    loss, stats = compute_text_kd_step_loss(
        model,
        proc,
        batches[0],
        device=torch.device("cpu"),
        rng=random.Random(11),
        max_seq_len=2048,
        beta_kd=0.55,
        tau_kd=1.5,
        use_wclip=True,
        js_pairs=1,
    )
    assert torch.isfinite(loss)
    assert stats["kd_frac"] == pytest.approx(1.0)
    loss.backward()
    assert any(p.grad is not None for p in model.head.parameters())
    assert all(p.grad is None for p in model.box_head.parameters())


def test_eg2_omni_vqa_and_multi_image_kd_parquet_roundtrip(tmp_path: Path) -> None:
    vqa_pq = _write_qwen4_vqa_parquet(tmp_path / "qwen4_vqa.parquet")

    # 1. Verify normalize_wave2_record parses QWEN4_KD_PARQUET_SCHEMA directly (previously returned None)
    raw_rows = pq.read_table(str(vqa_pq)).to_pylist()
    for r in raw_rows:
        norm = normalize_wave2_record(r)
        assert norm is not None
        assert norm["teacher_probs"] is not None
        assert norm["teacher_logits"] is not None

    # 2. Load Qwen4 VQA items + append a multi-image comparison item with soft KD labels
    vis_items, vstats = load_qwen4_vqa_vision_items([vqa_pq])
    assert len(vis_items) == 2
    assert vstats["cot_traces_withheld_from_student_prompt"] == 1
    assert all("VQA_COT_WITHHELD_TRACE" not in str(it["question"]) and "VQA_COT_WITHHELD_TRACE" not in str(it["state"]) for it in vis_items)

    img1 = _make_png_bytes((200, 100, 50))
    img2 = _make_png_bytes((50, 100, 200))
    vis_items.append(
        {
            "state": {"images": "<image> <image>"},
            "question": "Do both panels share the exact same background hue?",
            "options": {"false": "Different hues", "true": "Same hue"},
            "opt_keys": ["false", "true"],
            "kind": "noul",
            "target": [1.0, 0.0],
            "teacher_map": {"false": 0.93, "true": 0.07},
            "teacher_logits_map": {"false": -0.073, "true": -2.659},
            "image_bytes_list": [img1, img2],
            "infonce_caption": "Two distinct color panels side by side",
        }
    )

    prepped = [{**r, "images": _open_vision_images(r)} for r in vis_items]
    assert [len(it["images"]) for it in prepped] == [1, 1, 2]

    model, proc = _make_tiny_eg2()
    loss_vis, out_vis = _compute_decision_batch_loss(
        model,
        proc,
        prepped,
        device=torch.device("cpu"),
        max_seq_len=1024,
        kd_beta=0.70,
        kd_tau=1.6,
        use_wclip=True,
    )
    assert torch.isfinite(loss_vis)
    assert out_vis["stats"]["teacher_active_frac"] == pytest.approx(1.0)
    loss_con, con_stats = _compute_contrastive_vision_loss(
        model,
        model,
        proc,
        prepped,
        out_vis,
        device=torch.device("cpu"),
    )
    assert torch.isfinite(loss_con)
    assert "cos_rb" in con_stats
    (loss_vis + 0.35 * loss_con).backward()
    assert any(p.grad is not None for p in model.head.parameters())


def test_cli_dry_runs_plan_only_zero_cost(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text_pq = _write_qwen4_text_parquet(tmp_path / "qwen4_text.parquet")
    hk_pq = _write_highk_120_replay_parquet(tmp_path / "highk_120.parquet")
    vqa_pq = _write_qwen4_vqa_parquet(tmp_path / "qwen4_vqa.parquet")

    rc_h = herb150m_kd_main(
        [
            "--plan-only",
            "--kd-parquet",
            str(text_pq),
            "--high-k-replay-parquet",
            str(hk_pq),
        ]
    )
    assert rc_h == 0
    out_h = json.loads(capsys.readouterr().out)
    assert out_h["plan_only"] is True
    assert out_h["recipe_violations"] == []
    assert out_h["prod_baselines"]["fixed1k_di03_o1"] == pytest.approx(42.61)
    assert out_h["high_k_replay_audit"]["max_num_options"] == 120

    rc_t = eg2_text_main(
        [
            "--init-ckpt",
            str(tmp_path / "ckpt"),
            "--out-dir",
            str(tmp_path / "out_txt"),
            "--kd-parquet",
            str(text_pq),
            "--dry-run-config",
        ]
    )
    assert rc_t == 0
    out_t = json.loads(capsys.readouterr().out)
    assert out_t["dry_run"] is True
    assert out_t["qwen4_text_audit"]["admitted"] == 3

    rc_v = eg2_omni_main(
        [
            "--qwen4-vqa-parquet",
            str(vqa_pq),
            "--qwen4-text-parquet",
            str(text_pq),
            "--kd-beta",
            "0.70",
            "--kd-tau",
            "1.6",
            "--freeze-box-and-audio",
            "--dry-run-config",
        ]
    )
    assert rc_v == 0
    out_v = json.loads(capsys.readouterr().out)
    assert out_v["dry_run"] is True
    assert out_v["qwen4_vqa_audit"]["admitted"] == 2
    assert out_v["qwen4_text_audit"]["admitted"] == 3
    assert out_v["arm2g_baselines"]["multi_image_box_raw_acc50"] == pytest.approx(0.9750)


def _write_replay_mixed_parquet(path: Path, *, leak_state: str, leak_id: str) -> Path:
    rows = [
        {
            "id": "rep_clean_0",
            "source_family": "replay_clean",
            "source": "replay_clean",
            "state": json.dumps({"text": "Standard clean replay example."}),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Is clean?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}}}),
            "split": "train",
        },
        {
            "id": "rep_clean_1",
            "source_family": "replay_clean",
            "source": "replay_clean",
            "state": json.dumps({"text": "Second clean replay example."}),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Valid?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}}}),
            "split": "train",
        },
        {
            "id": "rep_blocked_src",
            "source_family": "fixed1k",
            "source": "fixed1k",
            "state": json.dumps({"text": "Leaked fixed1k replay row."}),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Leak?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
            "split": "train",
        },
        {
            "id": "rep_blocked_split",
            "source_family": "replay_clean",
            "source": "replay_clean",
            "state": json.dumps({"text": "Test split replay leak."}),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Leak?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
            "split": "test",
        },
        {
            "id": leak_id,
            "source_family": "replay_clean",
            "source": "replay_clean",
            "state": json.dumps({"text": "Firewall ID leak inside replay."}),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Leak?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
            "split": "train",
        },
        {
            "id": "rep_blocked_hash",
            "source_family": "replay_clean",
            "source": "replay_clean",
            "state": leak_state,
            "questions": json.dumps({"q0": {"type": "noul", "instructions": "Leak?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
            "split": "train",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), str(path))
    return path


def _make_qwen4_text_row(
    row_id: str,
    *,
    source: str = "unit_test",
    split: str = "train",
    state_obj: Any = None,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "source_family": source,
        "source": source,
        "workflow": "policy_check",
        "triplet_id": "",
        "state": json.dumps(state_obj if state_obj is not None else {"status": "ok", "id": row_id}),
        "questions": json.dumps(
            {"q0": {"type": "noul", "instructions": "Check policy compliance.", "criteria": {"false": "No", "true": "Yes"}}}
        ),
        "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}, "label": "true"}}),
        "teacher_probs": json.dumps({"q0": {"false": 0.08, "true": 0.92}}),
        "teacher_logits": json.dumps({"q0": {"false": -2.44, "true": -0.08}}),
        "target_models": "herb-150m",
        "modality": "text",
        "split": split,
        "license": "apache-2.0",
        "license_tier": "commercial_clean",
        "kd_mode": "1tok_logprob",
        "teacher_model": "Qwen4-35B-A3B",
        "valid_mass": 0.999,
        "cot_trace": "",
        "teacher_agrees_with_gold": True,
        "question_type": "noul",
        "num_options": 2,
        "image_bytes": None,
        "image_sha256": None,
        "infonce_caption": None,
    }


def _stub_herb150m_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    alpha_to_summary: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    import train_herb150m_qwen4_kd as h150_mod

    state: dict[str, Any] = {"cal_calls": [], "captured_target_rows": None, "captured_replay_rows": None}
    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = tmp_path / "eval_dir"
    eval_dir.mkdir(parents=True, exist_ok=True)
    kit_dir = tmp_path / "kit_dir"
    kit_dir.mkdir(parents=True, exist_ok=True)
    state["base_dir"] = base_dir
    state["eval_dir"] = eval_dir
    state["kit_dir"] = kit_dir

    def _fake_train(base_arg, target_rows, replay_rows, cfg, out_dir, **kwargs):
        state["captured_target_rows"] = list(target_rows)
        state["captured_replay_rows"] = list(replay_rows)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"steps": cfg.max_steps, "target_rows": len(target_rows), "replay_rows": len(replay_rows)}

    def _fake_blend(base_arg, donor_dir, out_dir, alpha):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return Path(out_dir)

    def _fake_cal(c_dir, val_p):
        state["cal_calls"].append({"ckpt_dir": str(c_dir), "val_parquet": str(val_p)})
        return {"n_eval": 16, "cal_a": [0.1, 0.1, 0.1], "cal_b": [0.0, 0.0, 0.0]}

    def _fake_subprocess_run(cmd, **kwargs):
        eval_out = Path(cmd[cmd.index("--out-dir") + 1])
        eval_out.mkdir(parents=True, exist_ok=True)
        matched_tag = next((k for k in alpha_to_summary if k in eval_out.name), None)
        assert matched_tag is not None, f"Unexpected eval out dir {eval_out.name}"
        (eval_out / "summary.json").write_text(json.dumps(alpha_to_summary[matched_tag]), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(h150_mod, "train_lwf_arm", _fake_train)
    monkeypatch.setattr(h150_mod, "build_wise_ft_blend", _fake_blend)
    monkeypatch.setattr(h150_mod, "fit_bundle_calibrator_on_val", _fake_cal)
    monkeypatch.setattr(h150_mod.subprocess, "run", _fake_subprocess_run)
    return state


def _write_holdout_suite_fixtures(
    fw_dir: Path,
    *,
    extra_fx_rows: Sequence[dict[str, Any]] = (),
    extra_sealed_rows: Sequence[dict[str, Any]] = (),
    extra_cert_rows: Sequence[dict[str, Any]] = (),
    extra_fw_index_ids: set[str] | None = None,
    extra_fw_index_hashes: set[str] | None = None,
) -> dict[str, Path]:
    fw_dir.mkdir(parents=True, exist_ok=True)
    fw_idx = EvalFirewallIndex(
        case_ids=set(extra_fw_index_ids or {"fw_seed_id_0"}),
        text_hashes=set(extra_fw_index_hashes or {text_fingerprint("Baseline seeded eval firewall string >= 16 chars.")}),
    )
    fw_json = fw_dir / "eval_firewall_v1.json"
    fw_idx.save(fw_json)

    fx_gz = fw_dir / "fixed-1k.jsonl.gz"
    fx_rows = [
        {
            "id": "fx1k_base_0",
            "state": {"context": "Baseline fixed1k holdout state text."},
            "questions": {"q0": {"type": "noul", "instructions": "Verify fixed1k row.", "criteria": {"false": "No", "true": "Yes"}}},
        },
        *extra_fx_rows,
    ]
    with gzip.open(fx_gz, "wt", encoding="utf-8") as fh:
        for r in fx_rows:
            fh.write(json.dumps(r) + "\n")

    sg_jsonl = fw_dir / "sealed_gate.jsonl"
    sg_rows = [
        {"id": "sg_base_0", "family_id": "sg_fam_0", "state": {"msg": "Sealed invariance base row."}, "question": "Check invariance?"},
        *extra_sealed_rows,
    ]
    sg_jsonl.write_text("\n".join(json.dumps(r) for r in sg_rows) + "\n", encoding="utf-8")

    cert_jsonl = fw_dir / "needle_32k_cert_v2_manifest.jsonl"
    cert_rows = [
        {"id": "cert_n32_base_0", "state": {"doc": "Needle 32K cert base manifest state."}, "question": "Find needle?"},
        *extra_cert_rows,
    ]
    cert_jsonl.write_text("\n".join(json.dumps(r) for r in cert_rows) + "\n", encoding="utf-8")

    return {
        "eval_firewall": fw_json,
        "fixed1k": fx_gz,
        "sealed_gate": sg_jsonl,
        "cert_manifest": cert_jsonl,
    }


def _holdout_cli_args(fw_paths: Mapping[str, Path]) -> list[str]:
    return [
        "--eval-firewall",
        str(fw_paths["eval_firewall"]),
        "--fixed1k",
        str(fw_paths["fixed1k"]),
        "--sealed-gate",
        str(fw_paths["sealed_gate"]),
        "--cert-manifest",
        str(fw_paths["cert_manifest"]),
    ]


def test_herb150m_trainer_evaluator_parity_gate_and_fail_closed_cal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kd_pq = _write_qwen4_text_parquet(tmp_path / "allowed_kd.parquet")
    rep_pq = tmp_path / "allowed_replay.parquet"
    write_parquet_atomic([_make_qwen4_text_row("rep_0", source="replay_unit")], rep_pq)
    val_pq = tmp_path / "val_balanced.parquet"
    write_parquet_atomic([_make_qwen4_text_row("val_0", source="val_unit")], val_pq)
    empty_val_pq = tmp_path / "empty_val.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=QWEN4_KD_PARQUET_SCHEMA), str(empty_val_pq))
    fw_paths = _write_holdout_suite_fixtures(tmp_path / "holdouts")
    fw_cli = _holdout_cli_args(fw_paths)

    # 1. Positive path: evaluator writes top-level `balanced_skill >= 42.61` -> exit 0, cal executed, survivor recorded
    pos_state = _stub_herb150m_pipeline(
        monkeypatch,
        tmp_path / "pos",
        alpha_to_summary={
            "a025": {"name": "wise_a025", "mode": "fixed1k", "balanced_skill": 43.15},
            "a060": {"name": "wise_a060", "mode": "fixed1k", "balanced_skill": 42.40},
        },
    )
    out_pos = tmp_path / "out_pos"
    rc_pos = herb150m_kd_main(
        [
            "--base-dir",
            str(pos_state["base_dir"]),
            "--kd-parquet",
            str(kd_pq),
            "--replay-parquet",
            str(rep_pq),
            "--val-parquet",
            str(val_pq),
            "--eval-dir",
            str(pos_state["eval_dir"]),
            "--kit-dir",
            str(pos_state["kit_dir"]),
            "--out-dir",
            str(out_pos),
            "--wise-alphas",
            "0.25,0.60",
            *fw_cli,
        ]
    )
    assert rc_pos == 0
    assert len(pos_state["cal_calls"]) == 2
    sum_pos = json.loads((out_pos / "run_summary.json").read_text(encoding="utf-8"))
    assert sum_pos["gate_passed"] is True
    assert sum_pos["num_survivors"] == 1
    assert sum_pos["promoted_survivors"][0]["alpha"] == pytest.approx(0.25)
    assert sum_pos["promoted_survivors"][0]["measured_fixed1k_di"] == pytest.approx(43.15)
    assert sum_pos["best_survivor"]["alpha"] == pytest.approx(0.25)
    assert sum_pos["firewall_registries"]["fixed1k"]["total_identities_added"] > 0

    # 2. Negative zero-survivor path (including exact `0.0` balanced_skill): MUST exit non-zero (!= 0)
    neg_state = _stub_herb150m_pipeline(
        monkeypatch,
        tmp_path / "neg",
        alpha_to_summary={
            "a025": {"name": "wise_a025", "mode": "fixed1k", "balanced_skill": 41.95},
            "a060": {"name": "wise_a060", "mode": "fixed1k", "balanced_skill": 0.0},
        },
    )
    out_neg = tmp_path / "out_neg"
    rc_neg = herb150m_kd_main(
        [
            "--base-dir",
            str(neg_state["base_dir"]),
            "--kd-parquet",
            str(kd_pq),
            "--replay-parquet",
            str(rep_pq),
            "--val-parquet",
            str(val_pq),
            "--eval-dir",
            str(neg_state["eval_dir"]),
            "--kit-dir",
            str(neg_state["kit_dir"]),
            "--out-dir",
            str(out_neg),
            "--wise-alphas",
            "0.25,0.60",
            *fw_cli,
        ]
    )
    assert rc_neg != 0
    sum_neg = json.loads((out_neg / "run_summary.json").read_text(encoding="utf-8"))
    assert sum_neg["gate_passed"] is False
    assert sum_neg["num_survivors"] == 0
    assert sum_neg["promoted_survivors"] == []
    assert sum_neg["failure_reason"] == "zero_candidates_passed_fixed1k_parity_gate"
    assert sum_neg["candidates"][1]["fixed1k_gate"]["measured_fixed1k_di"] == 0.0

    # 3. Negative missing or empty calibration validation parquet: MUST fail closed (never silent skip)
    with pytest.raises(FileNotFoundError):
        herb150m_kd_main(
            [
                "--base-dir",
                str(pos_state["base_dir"]),
                "--kd-parquet",
                str(kd_pq),
                "--replay-parquet",
                str(rep_pq),
                "--val-parquet",
                str(tmp_path / "does_not_exist.parquet"),
                "--out-dir",
                str(tmp_path / "out_missing_val"),
                *fw_cli,
            ]
        )

    with pytest.raises(ValueError, match="empty"):
        herb150m_kd_main(
            [
                "--base-dir",
                str(pos_state["base_dir"]),
                "--kd-parquet",
                str(kd_pq),
                "--replay-parquet",
                str(rep_pq),
                "--val-parquet",
                str(empty_val_pq),
                "--out-dir",
                str(tmp_path / "out_empty_val"),
                *fw_cli,
            ]
        )


def test_mandatory_row_level_exclusions_across_kd_and_replay_streams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leak_state = json.dumps({"context": "Confidential sealed gate prompt that must never train."})
    leak_id = "eval_sealed_id_999"
    fw_paths = _write_holdout_suite_fixtures(
        tmp_path / "holdouts",
        extra_fw_index_ids={leak_id},
        extra_fw_index_hashes={text_fingerprint(leak_state)},
    )
    fw_cli = _holdout_cli_args(fw_paths)
    fw_probe = build_holdout_identity_probe(fw_paths)

    # Allowed filenames containing embedded blocked source/split/eval-identity rows
    kd_pq = tmp_path / "allowed_teacher_kd_shard.parquet"
    write_parquet_atomic(
        [
            _make_qwen4_text_row("kd_ok_1", source="clean_synth", split="train"),
            _make_qwen4_text_row("kd_ok_2", source="clean_synth", split="train"),
            _make_qwen4_text_row("kd_bad_src_fixed1k", source="fixed1k", split="train"),
            _make_qwen4_text_row("kd_bad_src_cert", source="cert_suite_v2", split="train"),
            _make_qwen4_text_row("kd_bad_split_eval", source="clean_synth", split="eval"),
            _make_qwen4_text_row(leak_id, source="clean_synth", split="train"),
            _make_qwen4_text_row("kd_bad_hash", source="clean_synth", split="train", state_obj=json.loads(leak_state)),
        ],
        kd_pq,
    )

    hk_pq = tmp_path / "allowed_highk_shard.parquet"
    write_parquet_atomic(
        [
            _make_qwen4_text_row("hk_ok_1", source="highk_clean", split="train"),
            _make_qwen4_text_row("hk_bad_src_gate", source="sealed_gate", split="train"),
            _make_qwen4_text_row("hk_bad_split_sealed", source="highk_clean", split="sealed_gate"),
        ],
        hk_pq,
    )

    rep_pq = _write_replay_mixed_parquet(tmp_path / "allowed_replay_shard.parquet", leak_state=leak_state, leak_id=leak_id)
    val_pq = tmp_path / "val_clean.parquet"
    write_parquet_atomic([_make_qwen4_text_row("val_0", source="val_clean")], val_pq)

    # Direct loader verification
    rep_rows, rep_stats = load_replay_parquet_rows([rep_pq], blocked_eval_index=fw_probe)
    assert [r["id"] for r in rep_rows] == ["rep_clean_0", "rep_clean_1"]
    assert rep_stats["admitted"] == 2
    assert rep_stats["admitted_before_cap"] == 2
    assert rep_stats["admitted_after_cap"] == 2
    assert rep_stats["dropped"] == 4
    assert rep_stats["by_source"]["replay_clean"] == {
        "admitted_before_cap": 2,
        "admitted_after_cap": 2,
        "admitted": 2,
        "dropped_by_cap": 0,
        "dropped": 3,
        "dropped_by_reason": {"blocked_eval_hash": 1, "blocked_eval_id": 1, "blocked_split": 1},
    }
    assert rep_stats["by_source"]["fixed1k"] == {
        "admitted_before_cap": 0,
        "admitted_after_cap": 0,
        "admitted": 0,
        "dropped_by_cap": 0,
        "dropped": 1,
        "dropped_by_reason": {"blocked_source": 1},
    }

    # Full trainer invocation verifies zero leaked rows reach train_lwf_arm and manifest counts match
    st = _stub_herb150m_pipeline(
        monkeypatch,
        tmp_path / "excl_run",
        alpha_to_summary={"a025": {"name": "wise_a025", "mode": "fixed1k", "balanced_skill": 42.80}},
    )
    out_dir = tmp_path / "out_excl"
    rc = herb150m_kd_main(
        [
            "--base-dir",
            str(st["base_dir"]),
            "--kd-parquet",
            str(kd_pq),
            "--high-k-replay-parquet",
            str(hk_pq),
            "--replay-parquet",
            str(rep_pq),
            "--val-parquet",
            str(val_pq),
            "--eval-dir",
            str(st["eval_dir"]),
            "--kit-dir",
            str(st["kit_dir"]),
            "--out-dir",
            str(out_dir),
            "--wise-alphas",
            "0.25",
            *fw_cli,
        ]
    )
    assert rc == 0
    assert [r["id"] for r in st["captured_target_rows"]] == ["kd_ok_1", "kd_ok_2", "hk_ok_1"]
    assert sorted(r["id"] for r in st["captured_replay_rows"]) == ["rep_clean_0", "rep_clean_1"]

    manifest = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert manifest["kd_audit"]["admitted"] == 2
    assert manifest["kd_audit"]["dropped"] == 5
    assert manifest["high_k_replay_audit"]["admitted"] == 1
    assert manifest["high_k_replay_audit"]["dropped"] == 2
    assert manifest["replay_audit"]["admitted"] == 2
    assert manifest["replay_audit"]["dropped"] == 4
    assert manifest["exclusion_audit"]["admitted"] == 5
    assert manifest["exclusion_audit"]["admitted_after_cap"] == 5
    assert manifest["exclusion_audit"]["dropped"] == 11
    assert manifest["exclusion_audit"]["by_source"]["clean_synth"] == {
        "admitted_before_cap": 2,
        "admitted_after_cap": 2,
        "admitted": 2,
        "dropped_by_cap": 0,
        "dropped": 3,
        "dropped_by_reason": {"blocked_eval_hash": 1, "blocked_eval_id": 1, "blocked_split": 1},
    }
    assert manifest["exclusion_audit"]["by_source"]["cert_suite_v2"] == {
        "admitted_before_cap": 0,
        "admitted_after_cap": 0,
        "admitted": 0,
        "dropped_by_cap": 0,
        "dropped": 1,
        "dropped_by_reason": {"blocked_source": 1},
    }


def test_real_qwen4_schema_multi_image_eg2_loader_and_contrastive_roundtrip(tmp_path: Path) -> None:
    png_1 = _make_png_bytes((220, 30, 30))
    png_2 = _make_png_bytes((30, 220, 30))
    png_3 = _make_png_bytes((30, 30, 220))
    b64_1 = base64.b64encode(png_1).decode("ascii")
    b64_2 = base64.b64encode(png_2).decode("ascii")
    b64_3 = base64.b64encode(png_3).decode("ascii")

    rows = [
        {
            "id": "q4_multi_2img_0",
            "source_family": "multi_image_vqa",
            "source": "multi_view_train",
            "workflow": "claim_verify",
            "triplet_id": "",
            "state": json.dumps({"images": ["<image>", "<image>"], "images_b64": [b64_1, b64_2], "scene": "panel_pair"}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Do the two reference panels share the same solid color?",
                        "criteria": {"false": "Different colors", "true": "Same color"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}, "label": "false"}}),
            "teacher_probs": json.dumps({"q0": {"false": 0.93, "true": 0.07}}),
            "teacher_logits": json.dumps({"q0": {"false": -0.073, "true": -2.659}}),
            "target_models": "eg2-omni-vqa",
            "modality": "vision",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.997,
            "cot_trace": "MULTI_IMAGE_COT_HIDDEN",
            "teacher_agrees_with_gold": True,
            "question_type": "noul",
            "num_options": 2,
            "image_bytes": png_1,
            "image_sha256": bytes_sha256(png_1),
            "infonce_caption": "Side by side red and green reference panels",
        },
        {
            "id": "q4_multi_3img_1",
            "source_family": "multi_image_vqa",
            "source": "multi_view_train",
            "workflow": "vqa_mcq",
            "triplet_id": "",
            "state": json.dumps({"extra_images_b64": [f"data:image/png;base64,{b64_2}", b64_3]}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Which panel appears last in the three-image sequence?",
                        "criteria": {"red": "Red", "green": "Green", "blue": "Blue"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "choice", "probabilities": {"red": 0.0, "green": 0.0, "blue": 1.0}, "label": "blue"}}),
            "teacher_probs": json.dumps({"q0": {"red": 0.05, "green": 0.07, "blue": 0.88}}),
            "teacher_logits": json.dumps({"q0": {"red": -2.996, "green": -2.659, "blue": -0.128}}),
            "target_models": "eg2-omni-vqa",
            "modality": "vision",
            "split": "train",
            "license": "apache-2.0",
            "license_tier": "commercial_clean",
            "kd_mode": "1tok_logprob",
            "teacher_model": "Qwen4-35B-A3B",
            "valid_mass": 0.996,
            "cot_trace": "",
            "teacher_agrees_with_gold": True,
            "question_type": "choice",
            "num_options": 3,
            "image_bytes": png_1,
            "image_sha256": bytes_sha256(png_1),
            "infonce_caption": "Three color swatches ordered red green blue",
        },
    ]

    multi_pq = tmp_path / "qwen4_multi_image.parquet"
    write_parquet_atomic(rows, multi_pq)
    pf = pq.ParquetFile(str(multi_pq))
    assert pf.schema_arrow.names == QWEN4_KD_PARQUET_SCHEMA.names

    raw_rows = pq.read_table(str(multi_pq)).to_pylist()
    norms = [normalize_wave2_record(r) for r in raw_rows]
    assert all(n is not None for n in norms)
    assert [len(n["image_bytes_list"]) for n in norms] == [2, 3]
    assert all(n["teacher_probs"] is not None and n["teacher_logits"] is not None for n in norms)

    vis_items, vstats = load_qwen4_vqa_vision_items([multi_pq])
    assert len(vis_items) == 2
    assert vstats["multi_image_rows"] == 2
    assert vstats["cot_traces_withheld_from_student_prompt"] == 1
    assert vis_items[0]["state"]["images"] == "<image> <image>"
    assert vis_items[1]["state"]["images"] == "<image> <image> <image>"
    assert all("MULTI_IMAGE_COT_HIDDEN" not in str(it["state"]) and "MULTI_IMAGE_COT_HIDDEN" not in str(it["question"]) for it in vis_items)
    assert all(b64_2[:16] not in str(it["state"]) for it in vis_items)

    prepped = [{**it, "images": _open_vision_images(it)} for it in vis_items]
    assert [len(it["images"]) for it in prepped] == [2, 3]

    model, proc = _make_tiny_eg2()
    loss_vis, out_vis = _compute_decision_batch_loss(
        model,
        proc,
        prepped,
        device=torch.device("cpu"),
        max_seq_len=1024,
        kd_beta=0.70,
        kd_tau=1.6,
        use_wclip=True,
    )
    assert torch.isfinite(loss_vis)
    assert out_vis["stats"]["teacher_active_frac"] == pytest.approx(1.0)
    loss_con, con_stats = _compute_contrastive_vision_loss(
        model,
        model,
        proc,
        prepped,
        out_vis,
        device=torch.device("cpu"),
    )
    assert torch.isfinite(loss_con)
    assert "cos_rb" in con_stats
    (loss_vis + 0.35 * loss_con).backward()
    assert any(p.grad is not None for p in model.head.parameters())


def test_holdout_registries_jsonl_gz_absent_unsupported_empty_fail_closed_both_entrypoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import testforge.training.qwen4_kd_recipe as q4r

    # 1. Default CLI parsers on BOTH entry points configure non-None mandatory holdout specs
    h_args = build_herb150m_arg_parser().parse_args([])
    e_args = build_eg2_omni_arg_parser().parse_args([])
    h_specs = resolve_configured_holdout_specs(h_args)
    e_specs = resolve_configured_holdout_specs(e_args)
    assert set(h_specs.keys()) >= {"eval_firewall", "fixed1k", "sealed_gate", "cert_manifest_0"}
    assert set(e_specs.keys()) >= {"eval_firewall", "fixed1k", "sealed_gate", "cert_manifest_0"}
    assert str(h_specs["fixed1k"]).endswith("fixed-1k.jsonl.gz")

    kd_pq = _write_qwen4_text_parquet(tmp_path / "kd.parquet")
    rep_pq = tmp_path / "rep.parquet"
    write_parquet_atomic([_make_qwen4_text_row("rep_0", source="replay_unit")], rep_pq)
    val_pq = tmp_path / "val.parquet"
    write_parquet_atomic([_make_qwen4_text_row("val_0", source="val_unit")], val_pq)
    vqa_pq = _write_qwen4_vqa_parquet(tmp_path / "vqa.parquet")

    fw_paths = _write_holdout_suite_fixtures(tmp_path / "holdouts")
    fw_cli = _holdout_cli_args(fw_paths)

    bad_ext = tmp_path / "bad_manifest.csv"
    bad_ext.write_text("id,state\n1,2\n", encoding="utf-8")
    empty_gz = tmp_path / "empty_fixed1k.jsonl.gz"
    with gzip.open(empty_gz, "wt", encoding="utf-8") as fh:
        fh.write("")

    # Fail closed on missing, unsupported extension, or zero-identity registry at BOTH entry points (0 model loads!)
    for bad_flag in (str(tmp_path / "absent.jsonl.gz"), str(bad_ext), str(empty_gz)):
        with pytest.raises((FileNotFoundError, ValueError)):
            herb150m_kd_main(
                [
                    "--preflight-audit",
                    "--kd-parquet",
                    str(kd_pq),
                    "--replay-parquet",
                    str(rep_pq),
                    "--val-parquet",
                    str(val_pq),
                    "--eval-firewall",
                    str(fw_paths["eval_firewall"]),
                    "--fixed1k",
                    bad_flag,
                    "--sealed-gate",
                    str(fw_paths["sealed_gate"]),
                    "--cert-manifest",
                    str(fw_paths["cert_manifest"]),
                ]
            )

        with pytest.raises((FileNotFoundError, ValueError)):
            eg2_omni_main(
                [
                    "--preflight-audit",
                    "--qwen4-vqa-parquet",
                    str(vqa_pq),
                    "--eval-firewall",
                    str(fw_paths["eval_firewall"]),
                    "--fixed1k",
                    bad_flag,
                    "--sealed-gate",
                    str(fw_paths["sealed_gate"]),
                    "--cert-manifest",
                    str(fw_paths["cert_manifest"]),
                ]
            )

    # Also verify default args fail closed BEFORE training/model-load when default holdouts do not exist (hermetic)
    monkeypatch.setitem(q4r.DEFAULT_HOLDOUT_MANIFEST_PATHS, "eval_firewall", fw_paths["eval_firewall"])
    monkeypatch.setitem(q4r.DEFAULT_HOLDOUT_MANIFEST_PATHS, "sealed_gate", fw_paths["sealed_gate"])
    monkeypatch.setitem(q4r.DEFAULT_HOLDOUT_MANIFEST_PATHS, "cert_suite_v2_needle_32k", fw_paths["cert_manifest"])
    monkeypatch.setitem(q4r.DEFAULT_HOLDOUT_MANIFEST_PATHS, "fixed1k", tmp_path / "missing_default_fixed1k.jsonl.gz")
    with pytest.raises(FileNotFoundError):
        herb150m_kd_main(["--kd-parquet", str(kd_pq), "--replay-parquet", str(rep_pq), "--val-parquet", str(val_pq)])
    with pytest.raises(FileNotFoundError):
        eg2_omni_main(["--qwen4-vqa-parquet", str(vqa_pq)])

    # Confirm valid .jsonl.gz fixed-1k CLI run succeeds cleanly
    st = _stub_herb150m_pipeline(
        monkeypatch,
        tmp_path / "run_ok",
        alpha_to_summary={"a025": {"name": "wise_a025", "mode": "fixed1k", "balanced_skill": 42.90}},
    )
    rc = herb150m_kd_main(
        [
            "--base-dir",
            str(st["base_dir"]),
            "--kd-parquet",
            str(kd_pq),
            "--replay-parquet",
            str(rep_pq),
            "--val-parquet",
            str(val_pq),
            "--out-dir",
            str(tmp_path / "out_ok"),
            "--wise-alphas",
            "0.25",
            *fw_cli,
        ]
    )
    assert rc == 0


def test_equivalent_nested_sq_and_path_vs_embedded_image_identity_match(tmp_path: Path) -> None:
    sealed_png = _make_png_bytes((180, 20, 200))
    clean_png = _make_png_bytes((20, 180, 40))

    # Manifest image A stored ONLY by file path; Manifest image B stored ONLY as embedded image_bytes
    sealed_path_a = tmp_path / "holdout_dir" / "sealed_a.png"
    sealed_path_a.parent.mkdir(parents=True, exist_ok=True)
    sealed_path_a.write_bytes(sealed_png)

    holdout_sq = {
        "id": "fx_nested_original",
        "state": {"beta": "sealed-marker-xyz", "alpha": 99},
        "questions": {
            "q0": {
                "type": "choice",
                "instructions": "Pick the exact sealed option label.",
                "criteria": {"opt_a": "First", "opt_b": "Second"},
            }
        },
    }
    holdout_img_from_path = {
        "id": "fx_img_path_orig",
        "state": "Holdout visual state path only",
        "question": "Identify object in path image?",
        "image_path": "sealed_a.png",
    }
    clean_img_b = _make_png_bytes((200, 140, 10))
    holdout_img_from_bytes = {
        "id": "fx_img_bytes_orig",
        "state": "Holdout visual state bytes only",
        "question": "Check embedded seal?",
        "image_bytes": clean_img_b,
    }

    fx_gz = tmp_path / "holdout_dir" / "fixed-1k.jsonl.gz"
    with gzip.open(fx_gz, "wt", encoding="utf-8") as fh:
        for r in (holdout_sq, holdout_img_from_path):
            fh.write(json.dumps(r) + "\n")
    vqa_manifest = tmp_path / "holdout_dir" / "vqa_holdout.parquet"
    write_parquet_atomic(
        [
            {
                **{k: None for k in QWEN4_KD_PARQUET_SCHEMA.names},
                "id": holdout_img_from_bytes["id"],
                "source_family": "sealed_vqa",
                "source": "sealed_vqa",
                "state": json.dumps({"note": holdout_img_from_bytes["state"]}),
                "questions": json.dumps({"q0": {"type": "noul", "instructions": holdout_img_from_bytes["question"], "criteria": {"false": "No", "true": "Yes"}}}),
                "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
                "modality": "vision",
                "split": "eval",
                "image_bytes": clean_img_b,
                "image_sha256": bytes_sha256(clean_img_b),
            }
        ],
        vqa_manifest,
    )

    probe = build_holdout_identity_probe({"fixed1k": fx_gz, "vqa_holdout": vqa_manifest})

    # Rewritten ID + reordered JSON keys + normalized whitespace + renamed qid MUST still match fixed-1k.jsonl.gz
    text_kd_pq = tmp_path / "cand_text.parquet"
    write_parquet_atomic(
        [
            _make_qwen4_text_row("safe_txt_0", source="clean_src", split="train"),
            {
                **_make_qwen4_text_row("rewritten_changed_id_001", source="clean_src", split="train"),
                "state": '{"alpha":99,"beta":"sealed-marker-xyz"}',
                "questions": json.dumps(
                    {
                        "q_renamed": {
                            "type": "choice",
                            "instructions": "Pick   the exact  sealed   option label.",
                            "criteria": {"opt_b": "Second", "opt_a": "First"},
                        }
                    }
                ),
            },
        ],
        text_kd_pq,
    )
    txt_rows, txt_stats = load_qwen4_kd_parquet_rows([text_kd_pq], modality="text", blocked_eval_index=probe)
    assert [r["id"] for r in txt_rows] == ["safe_txt_0"]
    assert txt_stats["dropped"] == 1
    assert txt_stats["dropped_by_reason"] == {"blocked_eval_hash": 1}

    # Replay row with identical equivalent nested state+questions MUST also be excluded
    rep_pq = tmp_path / "cand_replay.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "rep_safe_0",
                    "source": "replay_clean",
                    "split": "train",
                    "state": json.dumps({"ok": "safe replay"}),
                    "questions": json.dumps({"q0": {"instructions": "Safe replay question?"}}),
                },
                {
                    "id": "rep_renamed_equivalent_leak",
                    "source": "replay_clean",
                    "split": "train",
                    "state": '{"alpha":99,"beta":"sealed-marker-xyz"}',
                    "questions": json.dumps({"q_alt": {"instructions": "Pick the exact sealed option label."}}),
                },
            ]
        ),
        str(rep_pq),
    )
    rep_rows, rep_stats = load_replay_parquet_rows([rep_pq], blocked_eval_index=probe)
    assert [r["id"] for r in rep_rows] == ["rep_safe_0"]
    assert rep_stats["dropped_by_reason"] == {"blocked_eval_hash": 1}

    # Image cross-match:
    # - Candidate 1 has ONLY embedded `image_bytes` matching holdout path-backed image `sealed_a.png`
    # - Candidate 2 has ONLY `image_path` pointing to copy of holdout embedded image `clean_img_b` (with safe fallback bytes/path)
    # - Candidate 3 is genuinely disjoint clean image
    cand_copy_b = tmp_path / "cand_dir" / "copy_of_b.png"
    cand_copy_b.parent.mkdir(parents=True, exist_ok=True)
    cand_copy_b.write_bytes(clean_img_b)
    cand_vis_pq = tmp_path / "cand_dir" / "cand_vqa.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "vis_safe_clean",
                    "source_family": "vqa_clean",
                    "source": "vqa_clean",
                    "state": json.dumps({"image": "<image>"}),
                    "questions": json.dumps({"q0": {"type": "noul", "instructions": "Is the clean panel green?", "criteria": {"false": "No", "true": "Yes"}}}),
                    "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 0.0, "true": 1.0}}}),
                    "teacher_probs": json.dumps({"q0": {"false": 0.05, "true": 0.95}}),
                    "teacher_logits": None,
                    "modality": "vision",
                    "split": "train",
                    "kd_mode": "1tok_logprob",
                    "valid_mass": 0.99,
                    "teacher_agrees_with_gold": True,
                    "question_type": "noul",
                    "num_options": 2,
                    "image_bytes": clean_png,
                    "image_path": None,
                },
                {
                    "id": "vis_dup_embedded_matches_path_holdout",
                    "source_family": "vqa_clean",
                    "source": "vqa_clean",
                    "state": json.dumps({"image": "<image>"}),
                    "questions": json.dumps({"q0": {"type": "noul", "instructions": "Disjoint caption phrasing.", "criteria": {"false": "No", "true": "Yes"}}}),
                    "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
                    "teacher_probs": json.dumps({"q0": {"false": 0.9, "true": 0.1}}),
                    "teacher_logits": None,
                    "modality": "vision",
                    "split": "train",
                    "kd_mode": "1tok_logprob",
                    "valid_mass": 0.99,
                    "teacher_agrees_with_gold": True,
                    "question_type": "noul",
                    "num_options": 2,
                    "image_bytes": sealed_png,
                    "image_path": None,
                },
                {
                    "id": "vis_dup_path_matches_embedded_holdout",
                    "source_family": "vqa_clean",
                    "source": "vqa_clean",
                    "state": json.dumps({"image": "<image>"}),
                    "questions": json.dumps({"q0": {"type": "noul", "instructions": "Another disjoint phrasing.", "criteria": {"false": "No", "true": "Yes"}}}),
                    "gold": json.dumps({"q0": {"type": "noul", "probabilities": {"false": 1.0, "true": 0.0}}}),
                    "teacher_probs": json.dumps({"q0": {"false": 0.9, "true": 0.1}}),
                    "teacher_logits": None,
                    "modality": "vision",
                    "split": "train",
                    "kd_mode": "1tok_logprob",
                    "valid_mass": 0.99,
                    "teacher_agrees_with_gold": True,
                    "question_type": "noul",
                    "num_options": 2,
                    "image_bytes": None,
                    "image_path": "copy_of_b.png",
                },
            ]
        ),
        str(cand_vis_pq),
    )

    vis_items, vis_stats = load_qwen4_vqa_vision_items([cand_vis_pq], blocked_eval_index=probe)
    assert len(vis_items) == 1
    assert vis_stats["admitted"] == 1
    assert vis_stats["dropped"] == 2
    assert vis_stats["dropped_by_reason"] == {"blocked_eval_hash": 2}


def test_capped_stream_before_vs_after_cap_per_source_counts(tmp_path: Path) -> None:
    kd_pq = tmp_path / "capped_kd.parquet"
    rows = [
        *[_make_qwen4_text_row(f"a_{i}", source="src_a", split="train") for i in range(4)],
        _make_qwen4_text_row("a_bad", source="src_a", split="eval"),
        *[_make_qwen4_text_row(f"b_{i}", source="src_b", split="train") for i in range(4)],
        _make_qwen4_text_row("b_bad", source="src_b", split="test"),
    ]
    write_parquet_atomic(rows, kd_pq)

    admitted_kd, kd_stats = load_qwen4_kd_parquet_rows([kd_pq], modality="text", max_rows=5, seed=17)
    assert len(admitted_kd) == 5
    assert kd_stats["admitted_before_cap"] == 8
    assert kd_stats["admitted_after_cap"] == 5
    assert kd_stats["admitted"] == 5
    assert kd_stats["dropped_by_cap"] == 3
    assert kd_stats["dropped"] == 2
    assert sum(kd_stats["admitted_before_cap_by_source"].values()) == 8
    assert sum(kd_stats["admitted_after_cap_by_source"].values()) == 5
    assert sum(kd_stats["dropped_by_cap_by_source"].values()) == 3
    for s in ("src_a", "src_b"):
        entry = kd_stats["by_source"][s]
        assert entry["admitted_before_cap"] == 4
        assert entry["admitted"] == entry["admitted_after_cap"]
        assert entry["admitted_before_cap"] - entry["admitted_after_cap"] == entry["dropped_by_cap"]
        assert entry["dropped"] == 1

    rep_rows, rep_stats = load_replay_parquet_rows([kd_pq], max_rows=3, seed=9)
    assert len(rep_rows) == 3
    assert rep_stats["admitted_before_cap"] == 8
    assert rep_stats["admitted_after_cap"] == 3
    assert rep_stats["dropped_by_cap"] == 5
    assert sum(rep_stats["admitted_after_cap_by_source"].values()) == 3
    assert sum(rep_stats["admitted_before_cap_by_source"].values()) == 8


def test_cli_preflight_audit_no_compute_both_entrypoints(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fw_paths = _write_holdout_suite_fixtures(tmp_path / "holdouts")
    fw_cli = _holdout_cli_args(fw_paths)

    kd_pq = tmp_path / "preflight_kd.parquet"
    write_parquet_atomic(
        [
            *[_make_qwen4_text_row(f"t_{i}", source="src_text", split="train") for i in range(4)],
            _make_qwen4_text_row("t_bad", source="fixed1k", split="train"),
        ],
        kd_pq,
    )
    rep_pq = tmp_path / "preflight_rep.parquet"
    write_parquet_atomic(
        [
            *[_make_qwen4_text_row(f"r_{i}", source="src_rep", split="train") for i in range(5)],
            _make_qwen4_text_row("r_bad", source="src_rep", split="eval"),
        ],
        rep_pq,
    )
    val_pq = tmp_path / "preflight_val.parquet"
    write_parquet_atomic([_make_qwen4_text_row("v_0", source="val_clean", split="train")], val_pq)
    vqa_pq = _write_qwen4_vqa_parquet(tmp_path / "preflight_vqa.parquet")

    # Guard against ANY heavy model training/loading during preflight
    import train_embeddinggemma2_omni as eg2_mod
    import train_herb150m_qwen4_kd as h150_mod

    monkeypatch.setattr(h150_mod, "train_lwf_arm", lambda *a, **kw: pytest.fail("train_lwf_arm must NOT run in preflight!"))
    monkeypatch.setattr(eg2_mod, "_train_and_certify", lambda *a, **kw: pytest.fail("_train_and_certify must NOT run in preflight!"))

    def _assert_registry_digests_pinned(doc: Mapping[str, Any]) -> None:
        expected_shas = {
            "eval_firewall": file_sha256(fw_paths["eval_firewall"]),
            "fixed1k": file_sha256(fw_paths["fixed1k"]),
            "sealed_gate": file_sha256(fw_paths["sealed_gate"]),
            "cert_manifest_0": file_sha256(fw_paths["cert_manifest"]),
        }
        assert doc["preflight_audit"] is True
        assert doc["gate_pass"] is True
        assert doc["gate_failure_reasons"] == []
        assert doc["registry_digests"] == expected_shas
        for reg_k, reg_sha in expected_shas.items():
            assert len(reg_sha) == 64
            assert doc["firewall_registries"][reg_k]["sha256"] == reg_sha
            assert doc["firewall_registries"][reg_k]["total_identities_added"] > 0

    # 1. 150M preflight audit (exercising `--check-firewall-only` alias + capped replay)
    rc_h = herb150m_kd_main(
        [
            "--check-firewall-only",
            "--kd-parquet",
            str(kd_pq),
            "--replay-parquet",
            str(rep_pq),
            "--replay-rows",
            "2",
            "--val-parquet",
            str(val_pq),
            *fw_cli,
        ]
    )
    assert rc_h == 0
    out_h = json.loads(capsys.readouterr().out)
    _assert_registry_digests_pinned(out_h)
    assert out_h["input_files_sha256"][str(kd_pq)] == file_sha256(kd_pq)
    assert out_h["input_files_sha256"][str(rep_pq)] == file_sha256(rep_pq)
    assert out_h["admitted_before_cap_by_source"] == {"src_rep": 5, "src_text": 4}
    assert out_h["admitted_after_cap_by_source"] == {"src_rep": 2, "src_text": 4}
    assert out_h["dropped_by_cap_by_source"]["src_rep"] == 3
    assert out_h["dropped_by_reason"] == {"blocked_source": 1, "blocked_split": 1}

    # 2. EG2-Omni preflight audit (`--preflight-audit` with VQA + capped text)
    rc_e = eg2_omni_main(
        [
            "--preflight-audit",
            "--qwen4-vqa-parquet",
            str(vqa_pq),
            "--qwen4-text-parquet",
            str(kd_pq),
            "--max-text-rows",
            "2",
            *fw_cli,
        ]
    )
    assert rc_e == 0
    out_e = json.loads(capsys.readouterr().out)
    _assert_registry_digests_pinned(out_e)
    assert out_e["input_files_sha256"][str(vqa_pq)] == file_sha256(vqa_pq)
    assert out_e["input_files_sha256"][str(kd_pq)] == file_sha256(kd_pq)
    assert out_e["admitted_before_cap_by_source"]["src_text"] == 4
    assert out_e["admitted_after_cap_by_source"]["src_text"] == 2
    assert out_e["admitted_after_cap_by_source"]["chartqa_train"] == 1
    assert out_e["admitted_after_cap_by_source"]["gqa_train"] == 1
    assert out_e["dropped_by_reason"] == {"blocked_source": 1}

    # 3. EG2 Text KD preflight audit
    rc_t = eg2_text_main(
        [
            "--init-ckpt",
            str(tmp_path / "unused_ckpt"),
            "--out-dir",
            str(tmp_path / "unused_out"),
            "--kd-parquet",
            str(kd_pq),
            "--max-per-source",
            "3",
            "--preflight-audit",
            *fw_cli,
        ]
    )
    assert rc_t == 0
    out_t = json.loads(capsys.readouterr().out)
    _assert_registry_digests_pinned(out_t)
    assert out_t["input_files_sha256"][str(kd_pq)] == file_sha256(kd_pq)
    assert out_t["admitted_before_cap_by_source"] == {"src_text": 4}
    assert out_t["admitted_after_cap_by_source"] == {"src_text": 3}

    # 4. Release gate MUST reject `--preflight-audit --allow-unprotected-no-firewall` with non-zero exit & gate_pass=False
    for entry_fn, argv in (
        (herb150m_kd_main, ["--preflight-audit", "--allow-unprotected-no-firewall", "--kd-parquet", str(kd_pq), "--replay-parquet", str(rep_pq), "--val-parquet", str(val_pq)]),
        (herb150m_kd_main, ["--check-firewall-only", "--allow-unprotected-no-firewall"]),
        (eg2_omni_main, ["--preflight-audit", "--allow-unprotected-no-firewall", "--qwen4-vqa-parquet", str(vqa_pq)]),
        (eg2_omni_main, ["--preflight-audit", "--allow-unprotected-no-firewall"]),
        (eg2_text_main, ["--init-ckpt", str(tmp_path / "unused_ckpt"), "--out-dir", str(tmp_path / "unused_out"), "--preflight-audit", "--allow-unprotected-no-firewall", "--kd-parquet", str(kd_pq)]),
        (eg2_text_main, ["--init-ckpt", str(tmp_path / "unused_ckpt"), "--out-dir", str(tmp_path / "unused_out"), "--preflight-audit", "--allow-unprotected-no-firewall"]),
    ):
        rc_fail = entry_fn(argv)
        assert rc_fail != 0
        fail_doc = json.loads(capsys.readouterr().out)
        assert fail_doc["preflight_audit"] is True
        assert fail_doc["gate_pass"] is False
        assert "unprotected_no_firewall_override_forbidden" in fail_doc["gate_failure_reasons"]
