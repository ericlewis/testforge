"""End-to-end compatibility, contract, and dry-run tests for Track 4 `qwen4_35b_a3b_50k` KD recipes."""

from __future__ import annotations

import copy
import io
import json
import random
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
from testforge.eval.eval_firewall import bytes_sha256  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2, HerbEmbeddingGemma2Config  # noqa: E402
from testforge.training.losses import logit_distillation_loss  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    ARM2G_OMNI_BASELINES,
    HERB150M_PROD_BASELINES,
    estimate_single_gpu_vast_cost,
    load_qwen4_kd_parquet_rows,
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
    load_qwen4_vqa_vision_items,
    main as eg2_omni_main,
)
from train_herb150m_qwen4_kd import main as herb150m_kd_main  # noqa: E402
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
