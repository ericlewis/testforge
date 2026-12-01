"""CPU unit tests for Herb-380M Vela3-Fast weight surgery, config, CLI, and Phase 5C KD."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from testforge.modeling.herb_380m_surgery import (
    HERB_380M_CONFIG_DEFAULTS,
    build_herb_380m_config_json,
    build_herb_380m_head,
    build_herb_380m_joint_head_config,
    convert_vela3_fast_state_dict,
)
from testforge.training.herb_380m_kd import LayerHiddenProjector, SameFamilySuperTeacherKD


def _make_synthetic_vela_sd(
    *,
    prefix: str = "",
    vocab_size: int = 49160,
    use_norm_aliases: bool = False,
) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    sd[f"{prefix}embed_tokens.weight"] = torch.randn(vocab_size, 1024, dtype=torch.bfloat16)
    in_norm = "attn_norm.weight" if use_norm_aliases else "input_layernorm.weight"
    post_norm = "mlp_norm.weight" if use_norm_aliases else "post_attention_layernorm.weight"

    for i in range(24):
        p = f"{prefix}layers.{i}."
        sd[f"{p}{in_norm}"] = torch.ones(1024, dtype=torch.bfloat16)
        sd[f"{p}{post_norm}"] = torch.ones(1024, dtype=torch.bfloat16)
        sd[f"{p}self_attn.q_proj.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
        sd[f"{p}self_attn.k_proj.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
        sd[f"{p}self_attn.v_proj.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
        sd[f"{p}self_attn.o_proj.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
        sd[f"{p}mlp.gate_proj.weight"] = torch.zeros(3072, 1024, dtype=torch.bfloat16)
        sd[f"{p}mlp.up_proj.weight"] = torch.zeros(3072, 1024, dtype=torch.bfloat16)
        sd[f"{p}mlp.down_proj.weight"] = torch.zeros(1024, 3072, dtype=torch.bfloat16)

    sd[f"{prefix}norm.weight"] = torch.ones(1024, dtype=torch.bfloat16)
    # Vela single-layer head keys that must be dropped
    sd[f"{prefix}w_p.weight"] = torch.zeros(256, 1024, dtype=torch.float32)
    sd[f"{prefix}w_q.weight"] = torch.zeros(256, 1024, dtype=torch.float32)
    sd[f"{prefix}w_o.weight"] = torch.zeros(256, 1024, dtype=torch.float32)
    sd[f"{prefix}cls_mlp.0.weight"] = torch.zeros(2048, 1024, dtype=torch.float32)
    sd[f"{prefix}log_tau"] = torch.tensor(-2.75, dtype=torch.float32)
    return sd


@pytest.mark.parametrize("in_prefix", ["", "backbone.", "enc.", "encoder."])
def test_convert_vela3_fast_state_dict_slices_vocab_and_drops_head(in_prefix: str) -> None:
    vela_sd = _make_synthetic_vela_sd(prefix=in_prefix, vocab_size=49160, use_norm_aliases=(in_prefix == "enc."))
    if in_prefix == "encoder.":
        # Real vllm-sr/vela3-fast has BOTH `encoder.norm.weight` (backbone RMSNorm) and top-level
        # `norm.weight`/`norm.bias` (Vela head LayerNorm) — verify backbone norm is preserved!
        vela_sd["encoder.norm.weight"] = torch.full((1024,), 2.5, dtype=torch.bfloat16)
        vela_sd["norm.weight"] = torch.full((1024,), 9.9, dtype=torch.float32)
        vela_sd["norm.bias"] = torch.zeros(1024, dtype=torch.float32)
    orig_embed = vela_sd[f"{in_prefix}embed_tokens.weight"]

    converted, report = convert_vela3_fast_state_dict(vela_sd, target_vocab_size=49152, prefix="backbone.")

    assert "backbone.embed_tokens.weight" in converted
    out_embed = converted["backbone.embed_tokens.weight"]
    assert out_embed.shape == (49152, 1024)
    assert torch.equal(out_embed, orig_embed[:49152, :])

    assert report["source_embed_shape"] == [49160, 1024]
    assert report["sliced_embed_shape"] == [49152, 1024]
    assert report["num_layers_copied"] == 24
    # 1 embed + 24 * 9 layer tensors + 1 norm = 218
    assert len(report["copied_keys"]) == 218
    assert len(converted) == 218
    if in_prefix == "encoder.":
        assert torch.allclose(converted["backbone.norm.weight"].float(), torch.full((1024,), 2.5))
        assert "norm.weight" in report["dropped_keys"]
        assert "norm.bias" in report["dropped_keys"]
    else:
        assert len(report["dropped_keys"]) == 5
    for dropped_name in ("w_p.weight", "w_q.weight", "w_o.weight", "cls_mlp.0.weight", "log_tau"):
        assert f"{in_prefix}{dropped_name}" in report["dropped_keys"]
    del vela_sd, converted, orig_embed, out_embed
    gc.collect()


def test_convert_vela3_fast_state_dict_strict_shape_and_missing_checks() -> None:
    sd = _make_synthetic_vela_sd(vocab_size=49160)
    orig_gate = sd["layers.5.mlp.gate_proj.weight"]
    sd["layers.5.mlp.gate_proj.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Shape mismatch"):
        convert_vela3_fast_state_dict(sd)

    sd["layers.5.mlp.gate_proj.weight"] = orig_gate
    del sd["layers.23.self_attn.o_proj.weight"]
    with pytest.raises(ValueError, match="Missing 1 required"):
        convert_vela3_fast_state_dict(sd)
    del sd, orig_gate
    gc.collect()


@dataclass
class _DummyQuestion:
    question_type: int
    question_span: tuple[int, int]
    option_spans: list[tuple[int, int]]


@dataclass
class _DummyRecord:
    questions: list[_DummyQuestion]


def test_build_herb_380m_head_forward_choice_score_noul() -> None:
    head = build_herb_380m_head(
        num_layers=24,
        hidden_size=1024,
        width=512,
        layer_stride=4,
        num_sab_layers=1,
        num_sab_heads=8,
    )
    assert head.hidden_size == 1024
    assert head.width == 512
    assert head.scalar_mix is not None
    assert head.scalar_mix.selected_indices == [3, 7, 11, 15, 19, 23]
    for p in head.parameters():
        assert p.dtype == torch.float32

    hidden_map = {idx: torch.randn(1, 20, 1024, dtype=torch.float32) * 0.05 for idx in head.scalar_mix.selected_indices}
    records = [
        _DummyRecord(
            questions=[
                # Clef types: 1=choice, 2=score, 0=noul
                _DummyQuestion(question_type=1, question_span=(1, 4), option_spans=[(5, 7), (7, 9), (9, 11), (11, 13)]),
                _DummyQuestion(question_type=2, question_span=(1, 4), option_spans=[(5, 7), (7, 9), (9, 11)]),
                _DummyQuestion(question_type=0, question_span=(1, 4), option_spans=[(5, 7), (7, 9)]),
            ]
        )
    ]
    mixed = {
        0: head.scalar_mix(hidden_map, q_types=torch.tensor([0])),
        1: head.scalar_mix(hidden_map, q_types=torch.tensor([1])),
        2: head.scalar_mix(hidden_map, q_types=torch.tensor([2])),
    }
    logits = head.score_from_spans(mixed, records)
    assert logits.shape == (3, 4)
    assert torch.isfinite(logits).all()
    # Padding slots on score (3 opts) and noul (2 opts) must be masked to -1e4
    assert float(logits[1, 3]) == pytest.approx(-1e4)
    assert float(logits[2, 2]) == pytest.approx(-1e4)
    assert float(logits[2, 3]) == pytest.approx(-1e4)


def test_build_herb_380m_config_json_candle_schema() -> None:
    base_v114 = {
        "architectures": ["UltrabertModel"],
        "model_type": "ultrabert",
        "hidden_size": 768,
        "intermediate_size": 1024,
        "num_attention_heads": 6,
        "num_key_value_heads": 6,
        "num_hidden_layers": 24,
        "vocab_size": 49152,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
    }
    vela_cfg = {"vocab_size": 49160, "initializer_range": 0.02, "attention_bias": False}
    cfg = build_herb_380m_config_json(base_v114, vela_config=vela_cfg, head_width=512)

    assert cfg["model_type"] == "ultrabert"
    assert cfg["hidden_size"] == 1024
    assert cfg["intermediate_size"] == 3072
    assert cfg["num_attention_heads"] == 8
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["num_hidden_layers"] == 24
    assert cfg["vocab_size"] == 49152
    assert cfg["head_width"] == 512
    assert cfg["attention_windows"] == HERB_380M_CONFIG_DEFAULTS["attention_windows"]
    assert cfg["rope_theta"] == HERB_380M_CONFIG_DEFAULTS["rope_theta"]

    jh_cfg = build_herb_380m_joint_head_config(head_width=512)
    assert jh_cfg["hidden_size"] == 1024
    assert jh_cfg["width"] == 512
    assert jh_cfg["sab_heads"] == 8
    assert jh_cfg["sab_ffn"] == 1024


def test_same_family_super_teacher_kd_3level_loss_and_grads() -> None:
    kd = SameFamilySuperTeacherKD(num_taps=6, student_dim=768, teacher_dim=1024)
    assert isinstance(kd.hidden_projector, LayerHiddenProjector)
    assert len(kd.hidden_projector.projectors) == 6

    q_cnt, max_k = 4, 3
    student_logits = torch.randn(q_cnt, max_k, requires_grad=True)
    teacher_logits = torch.tensor(
        [
            [3.0, 0.5, -1.0],   # argmax 0 == gold 0 (agree)
            [-1.0, 4.0, 0.2],   # argmax 1 != gold 2 (disagree -> gold-gated CE)
            [0.1, 0.2, 2.5],    # argmax 2 == gold 2 (agree)
            [2.0, 0.1, -0.5],   # argmax 0 == gold 0 (agree)
        ],
        dtype=torch.float32,
    )
    gold_idx = torch.tensor([0, 2, 2, 0], dtype=torch.long)
    opt_mask = torch.tensor(
        [
            [True, True, True],
            [True, True, True],
            [True, True, True],
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    student_taps = [torch.randn(10, 768, requires_grad=True) for _ in range(6)]
    teacher_taps = [torch.randn(10, 1024) for _ in range(6)]
    student_opt_vecs = torch.randn(q_cnt, max_k, 384, requires_grad=True)
    teacher_opt_vecs = torch.randn(q_cnt, max_k, 512)

    loss, metrics = kd.compute_super_teacher_kd_loss(
        student_logits,
        teacher_logits,
        gold_idx=gold_idx,
        student_taps=student_taps,
        teacher_taps=teacher_taps,
        student_opt_vecs=student_opt_vecs,
        teacher_opt_vecs=teacher_opt_vecs,
        opt_mask=opt_mask,
        tau=1.8,
        alpha_logit=0.70,
        alpha_hid=0.15,
        alpha_rel=0.15,
    )
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    assert metrics["teacher_agree_rate"] == pytest.approx(0.75)
    assert metrics["logit"] > 0.0
    assert metrics["hidden"] > 0.0
    assert metrics["relation"] > 0.0

    loss.backward()
    assert student_logits.grad is not None and student_logits.grad.abs().sum() > 0
    assert student_opt_vecs.grad is not None and student_opt_vecs.grad.abs().sum() > 0
    for s_tap in student_taps:
        assert s_tap.grad is not None and s_tap.grad.abs().sum() > 0
    for proj in kd.hidden_projector.projectors:
        assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0


def test_build_herb_380m_init_cli_bundle_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import build_herb_380m_init as cli

    vela_dir = tmp_path / "vela3"
    v114_dir = tmp_path / "v114"
    out_dir = tmp_path / "out_380m"
    vela_dir.mkdir()
    v114_dir.mkdir()

    (vela_dir / "model.safetensors").write_bytes(b"stub")
    (vela_dir / "config.json").write_text(json.dumps({"vocab_size": 49160, "initializer_range": 0.02}))
    (v114_dir / "config.json").write_text(json.dumps({"model_type": "ultrabert", "vocab_size": 49152}))
    (v114_dir / "decision_config.json").write_text(json.dumps({"backbone_id": "ericlewis/herb-150m", "head_width": 384}))
    (v114_dir / "tokenizer.json").write_text("{}")

    vela_sd = _make_synthetic_vela_sd(vocab_size=49160)
    saved_bundles: dict[str, dict[str, torch.Tensor]] = {}

    monkeypatch.setattr(cli, "_load_safetensors", lambda _p: vela_sd)
    monkeypatch.setattr(cli, "_save_safetensors", lambda sd, p: saved_bundles.__setitem__(p.name, sd))

    report = cli.build_herb_380m_init_bundle(
        vela3_dir=vela_dir,
        template_v114_dir=v114_dir,
        out_dir=out_dir,
        head_width=512,
        verify_forward=True,
    )

    assert "model.safetensors" in saved_bundles
    assert "joint_head.safetensors" in saved_bundles
    assert saved_bundles["model.safetensors"]["embed_tokens.weight"].shape == (49152, 1024)
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "joint_head_config.json").is_file()
    assert (out_dir / "decision_config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "surgery_report.json").is_file()
    assert saved_bundles["joint_head.safetensors"]["rank_gate"].shape == ()
    assert report["forward_sanity"]["ok"] is True
    del saved_bundles, vela_sd
    gc.collect()


def test_normalize_portable_head_state_dict_enforces_scalar_rank_gate() -> None:
    from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict

    out = normalize_portable_head_state_dict(
        {
            "rank_gate": torch.tensor([0.25], dtype=torch.bfloat16),
            "log_scale": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        }
    )
    assert out["rank_gate"].shape == ()
    assert out["rank_gate"].dtype == torch.float32
    assert float(out["rank_gate"].item()) == pytest.approx(0.25)
    assert out["log_scale"].shape == (3,)

    with pytest.raises(ValueError, match="1-element scalar tensor"):
        normalize_portable_head_state_dict({"rank_gate": torch.tensor([0.25, 0.5])})
