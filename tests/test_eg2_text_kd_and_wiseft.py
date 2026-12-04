"""Unit tests for Stage 2.2 text-KD, English breakout, and WiSE-FT EG2 soup helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from scripts.summarize_di03_english_split import classify_row_language
from scripts.train_eg2_text_kd import (
    build_arg_parser,
    build_length_bucketed_batches,
    compute_text_kd_step_loss,
    configure_eg2_text_only_trainable,
    configure_leverA_architecture,
    is_english_text_row,
    parsed_example_to_eg2_item,
    upsample_text_kd_items,
)
from scripts.wise_ft_eg2 import soup_eg2_checkpoints
from tests.test_di_herb_eg2_engine import _DummyOffsetTokenizer
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    build_eg2_param_groups,
    load_eg2_checkpoint,
    prepare_eg2_decision_batch,
    save_eg2_checkpoint,
)


def _make_tiny_eg2() -> HerbEmbeddingGemma2:
    from scripts.train_embeddinggemma2_omni import _build_tiny_eg2_config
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
    return HerbEmbeddingGemma2(backbone, cfg)


def test_is_english_text_row_and_di03_language_classifier() -> None:
    assert is_english_text_row({"metadata": {"lang": "En"}}, "Check status", "Account state") is True
    assert is_english_text_row({"metadata": {"lang": "Ar"}}, "Check status", "Account state") is False
    assert is_english_text_row({"metadata": {"locale": "jp"}}, "Pick item", "Item info") is False
    assert is_english_text_row({}, "Select option", "مرحبا بالعالم هذا نص عربي طويل جدا للاختبار " * 3) is False

    assert classify_row_language({"metadata": {"lang": "En"}}) == "english"
    assert classify_row_language({"metadata": {"lang": "Ar"}}) == "non_english"
    assert classify_row_language({"metadata": {"locale": "es"}}) == "non_english"
    assert classify_row_language({}) == "english"


def test_wise_ft_eg2_soup_interpolates_and_resets_calibration(tmp_path: Path) -> None:
    m1 = _make_tiny_eg2()
    m2 = _make_tiny_eg2()
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)
    m1.config.cal_a = [0.5, 0.2, 0.1]
    d1 = save_eg2_checkpoint(m1, tmp_path / "c1")
    d2 = save_eg2_checkpoint(m2, tmp_path / "c2")

    out = soup_eg2_checkpoints([d1, d2], [0.25, 0.75], tmp_path / "soup")
    cfg = json.loads((out / "herb_eg2_config.json").read_text(encoding="utf-8"))
    assert cfg["cal_a"] == [0.0, 0.0, 0.0]

    from safetensors.torch import load_file

    heads = load_file(str(out / "herb_eg2_heads.safetensors"))
    bb = load_file(str(out / "backbone/model.safetensors"))
    assert torch.allclose(heads["logit_scale"], torch.tensor(2.5))
    emb_key = next(k for k in bb.keys() if "embed_tokens.weight" in k)
    assert torch.allclose(bb[emb_key], torch.full_like(bb[emb_key], 2.5))


def test_configure_text_only_and_text_kd_step_loss_backward() -> None:
    model = _make_tiny_eg2()
    counts = configure_eg2_text_only_trainable(model)
    assert counts["trainable_text_backbone"] > 0
    assert counts["trainable_head"] > 0
    assert counts["frozen_total"] > 0
    assert all(not p.requires_grad for p in model.box_head.parameters())

    proc = _DummyOffsetTokenizer()
    chunk = [
        {
            "state": "Refund status: paid",
            "question": "Approve refund?",
            "kind": "choice",
            "options": {"a": "Approve", "b": "Reject", "c": "Hold"},
            "gold_map": {"a": 1.0, "b": 0.0, "c": 0.0},
            "teacher_map": {"a": 0.85, "b": 0.10, "c": 0.05},
        },
        {
            "state": "Verified receipt",
            "question": "Is valid?",
            "kind": "noul",
            "options": {"false": "No", "true": "Yes"},
            "gold_map": {"true": 1.0, "false": 0.0},
            "teacher_map": None,
        },
    ]
    loss, stats = compute_text_kd_step_loss(
        model,
        proc,
        chunk,
        device=torch.device("cpu"),
        rng=random.Random(7),
        max_seq_len=512,
        js_pairs=1,
    )
    assert torch.isfinite(loss)
    assert 0.0 <= stats["kd_frac"] <= 1.0
    loss.backward()
    assert any(p.grad is not None for p in model.head.parameters())


def test_leverA_head_upgrade_warmstart_sliding_window_and_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers
    from testforge.core.types import DecisionQuestion, OptionSpec
    from testforge.training.losses import audit_zero_wd_names

    # 1. Verify opt-in CLI defaults stay unchanged
    parser = build_arg_parser()
    def_args = parser.parse_args(["--init-ckpt", "a", "--data-root", "b", "--out-dir", "c"])
    assert def_args.sliding_window == 0
    assert def_args.head_width == 0
    assert def_args.sab_heads == 0
    assert def_args.sab_ffn == 0
    assert def_args.scalar_mix_stride == 0
    assert def_args.per_type_scalar_mix is None
    assert def_args.longctx_repeat == 1
    assert def_args.high_k_repeat == 1

    # 2. No-op when Lever A flags remain at default
    model = _make_tiny_eg2()
    orig_head = model.head
    lm = model.backbone.language_model
    orig_rope_theta = getattr(lm.config, "rope_theta", None)
    noop_info = configure_leverA_architecture(model)
    assert noop_info == {"sliding_window_updated": False, "head_rebuilt": False}
    assert model.head is orig_head

    # 3. Populate recognizable warm-start weights before Lever A upgrade
    with torch.no_grad():
        orig_head.span_pool.q_query.fill_(0.25)
        orig_head.span_pool.o_query.fill_(-0.15)
        orig_head.log_scale.copy_(torch.tensor([1.1, 1.2, 1.3]))
        orig_head.card_slope.copy_(torch.tensor([0.2, 0.3, 0.4]))
        orig_head.lin_gate.copy_(torch.tensor([0.5, 0.6, 0.7]))
        orig_head.rank_gate.fill_(0.42)
        # Tiny model has 6 layers; stride=2 -> [1, 3, 5], so norms[2] corresponds to layer 5
        orig_head.scalar_mix.norms[2].weight.fill_(1.75)

    info = configure_leverA_architecture(
        model,
        sliding_window=128,
        head_width=48,
        sab_heads=4,
        sab_ffn=96,
        scalar_mix_stride=6,
        per_type_scalar_mix=True,
    )
    assert info["sliding_window_updated"] is True
    assert info["sliding_window"] == 128
    assert info["head_rebuilt"] is True
    assert info["copied_scalar_mix_norm_layers"] == [5]
    assert lm.config.sliding_window == 128
    assert model.backbone.config.text_config.sliding_window == 128
    assert getattr(lm.config, "rope_theta", None) == orig_rope_theta
    for idx, layer in enumerate(lm.layers):
        if lm.config.layer_types[idx] == "sliding_attention":
            assert layer.self_attn.sliding_window == 129
        else:
            assert layer.self_attn.sliding_window is None

    assert model.head is not orig_head
    assert model.head.width == 48
    assert model.head.per_type_scalar_mix is True
    assert list(model.head.scalar_mix.selected_indices) == [5]
    assert model.config.head_width == 48
    assert model.config.sab_heads == 4
    assert model.config.sab_ffn == 96
    assert model.config.scalar_mix_stride == 6
    assert model.config.per_type_scalar_mix is True

    assert torch.allclose(model.head.span_pool.q_query, torch.full_like(model.head.span_pool.q_query, 0.25))
    assert torch.allclose(model.head.span_pool.o_query, torch.full_like(model.head.span_pool.o_query, -0.15))
    assert torch.allclose(model.head.log_scale, torch.tensor([1.1, 1.2, 1.3]))
    assert torch.allclose(model.head.card_slope, torch.tensor([0.2, 0.3, 0.4]))
    assert torch.allclose(model.head.lin_gate, torch.tensor([0.5, 0.6, 0.7]))
    assert torch.allclose(model.head.rank_gate, torch.tensor(0.42))
    assert torch.allclose(model.head.scalar_mix.norms[0].weight, torch.full((32,), 1.75))

    configure_eg2_text_only_trainable(model)
    param_groups = build_eg2_param_groups(model, lr_trunk=2e-5, lr_towers=0.0, lr_head=4e-4, llrd=0.92)
    assert audit_zero_wd_names(param_groups) == []

    # Save & reload checkpoint round-trip preserves backbone sliding_window & herb_eg2_config
    saved_dir = save_eg2_checkpoint(model, tmp_path / "leverA_ckpt")
    bb_cfg = json.loads((saved_dir / "backbone" / "config.json").read_text(encoding="utf-8"))
    eg2_cfg = json.loads((saved_dir / "herb_eg2_config.json").read_text(encoding="utf-8"))
    assert bb_cfg["text_config"]["sliding_window"] == 128
    assert eg2_cfg["head_width"] == 48
    assert eg2_cfg["sab_heads"] == 4
    assert eg2_cfg["sab_ffn"] == 96
    assert eg2_cfg["scalar_mix_stride"] == 6
    assert eg2_cfg["per_type_scalar_mix"] is True

    proc = _DummyOffsetTokenizer()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: proc))
    reloaded, _ = load_eg2_checkpoint(saved_dir, device="cpu")
    assert reloaded.backbone.language_model.config.sliding_window == 128
    assert reloaded.config.head_width == 48
    assert reloaded.config.per_type_scalar_mix is True
    for idx, layer in enumerate(reloaded.backbone.language_model.layers):
        if reloaded.backbone.language_model.config.layer_types[idx] == "sliding_attention":
            assert layer.self_attn.sliding_window == 129
        else:
            assert layer.self_attn.sliding_window is None

    batch = prepare_eg2_decision_batch(
        proc,
        [{"state": "Invoice 42", "question": "Approve?", "options": {"false": "No", "true": "Yes"}, "kind": "noul"}],
    )
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        out_orig = model(
            mode="decisions",
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
        )["logits"]
        out_rel = reloaded(
            mode="decisions",
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
        )["logits"]
        assert torch.allclose(out_orig, out_rel, atol=0.0)

    # 4. max_state_chars=0 disables hard_cap while positive cap filters oversized states
    dq = DecisionQuestion(
        qid="q0",
        kind="choice",
        prompt="Select bucket",
        options=[
            OptionSpec(id="a", label="A", description="A"),
            OptionSpec(id="b", label="B", description="B"),
        ],
        target_probs=[1.0, 0.0],
    )
    long_ex = {"question": dq, "raw_state": "x" * 35000, "state_text": "x" * 35000, "source": "v21"}
    assert parsed_example_to_eg2_item(long_ex, max_state_chars=9000) is None
    kept_long = parsed_example_to_eg2_item(long_ex, max_state_chars=0)
    assert kept_long is not None and len(kept_long["state"]) == 35000

    # 5. Upsampling repeats (--longctx-repeat & --high-k-repeat) and 16K single-item batch retention
    raw_items = [
        {"id": "v21", "pack_tag": "v21_longctx", "kind": "choice", "options": {"a": "A", "b": "B"}, "approx_chars": 36000},
        {"id": "rep", "pack_tag": "replay_longctx", "kind": "noul", "options": {"false": "No", "true": "Yes"}, "approx_chars": 16000},
        {"id": "hk", "pack_tag": "v55_allow380_500k", "kind": "choice", "options": {f"k{i}": str(i) for i in range(10)}, "approx_chars": 400},
        {"id": "sc8", "pack_tag": "v55_allow380_500k", "kind": "score", "options": {f"k{i}": str(i) for i in range(8)}, "approx_chars": 400},
        {"id": "std", "pack_tag": "stage1_v19", "kind": "choice", "options": {"a": "A", "b": "B"}, "approx_chars": 300},
    ]
    up = upsample_text_kd_items(raw_items, longctx_repeat=3, high_k_repeat=2)
    ids = [it["id"] for it in up]
    assert ids.count("v21") == 3
    assert ids.count("rep") == 3
    assert ids.count("hk") == 2
    assert ids.count("sc8") == 1
    assert ids.count("std") == 1

    # Even when est_tok (16384) > max_batch_tokens (8000), single long items must not be dropped
    batches = build_length_bucketed_batches(
        up,
        rng=random.Random(11),
        short_bs=8,
        med_bs=4,
        long_bs=2,
        max_batch_tokens=8000,
        max_seq_len=16384,
    )
    flat_ids = [it["id"] for b in batches for it in b]
    assert sorted(flat_ids) == sorted(ids)
    v21_batches = [b for b in batches if any(it["id"] == "v21" for it in b)]
    assert len(v21_batches) == 3 and all(len(b) == 1 for b in v21_batches)


def _populate_distinct_head_weights(head: torch.nn.Module) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for idx, (name, param) in enumerate(head.named_parameters(), start=1):
            fill = torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape) * 0.01 + idx * 0.5
            param.copy_(fill)
            snap[name] = param.detach().clone()
    return snap


def test_leverA_warmstart_preserves_compatible_tensors_and_records_inventories() -> None:
    # 1. Unchanged-load: default args OR matching explicit flags keep exact head object & tensors
    m_same = _make_tiny_eg2()
    snap_same = _populate_distinct_head_weights(m_same.head)
    orig_head = m_same.head
    info_same = configure_leverA_architecture(
        m_same,
        head_width=int(m_same.config.head_width),
        sab_heads=int(m_same.config.sab_heads),
        sab_ffn=int(m_same.config.sab_ffn),
        scalar_mix_stride=int(m_same.config.scalar_mix_stride),
        per_type_scalar_mix=bool(m_same.config.per_type_scalar_mix),
    )
    assert info_same == {"sliding_window_updated": False, "head_rebuilt": False}
    assert m_same.head is orig_head
    for name, p in m_same.head.named_parameters():
        assert torch.allclose(p, snap_same[name], atol=0.0)

    # 2. Stride-only override: preserve ALL scoring tensors + gamma, remap norms & layer_logits by layer index, 0 reset
    m_stride = _make_tiny_eg2()
    snap_stride = _populate_distinct_head_weights(m_stride.head)
    info_stride = configure_leverA_architecture(m_stride, scalar_mix_stride=6)
    assert info_stride["head_rebuilt"] is True
    assert info_stride["copied_scalar_mix_norm_layers"] == [5]
    inv_stride = info_stride["head_tensor_transfer"]
    copied_s, remapped_s, reset_s = set(inv_stride["copied"]), set(inv_stride["remapped"]), set(inv_stride["reset"])
    all_names_s = {n for n, _ in m_stride.head.named_parameters()}
    assert copied_s | remapped_s | reset_s == all_names_s
    assert copied_s.isdisjoint(remapped_s) and copied_s.isdisjoint(reset_s) and remapped_s.isdisjoint(reset_s)
    assert reset_s == set()
    assert remapped_s == {"scalar_mix.norms.0.weight", "scalar_mix.layer_logits"}
    for scoring_name in (
        "q_proj.weight",
        "o_proj.weight",
        "rank_mlp.0.weight",
        "rank_mlp.2.weight",
        "sab.qkv.weight",
        "sab.out_proj.weight",
        "sab.ffn_in.weight",
        "sab.ffn_out.weight",
        "lin_norm.weight",
        "lin_readout.weight",
        "scalar_mix.gamma",
    ):
        assert scoring_name in copied_s
        assert torch.allclose(dict(m_stride.head.named_parameters())[scoring_name], snap_stride[scoring_name], atol=0.0)
    # Old stride=2 selected [1, 3, 5]; index 2 corresponds to layer 5
    assert torch.allclose(m_stride.head.scalar_mix.norms[0].weight, snap_stride["scalar_mix.norms.2.weight"], atol=0.0)
    assert torch.allclose(m_stride.head.scalar_mix.layer_logits[0], snap_stride["scalar_mix.layer_logits"][2], atol=0.0)

    # 3. per_type_scalar_mix-only override: scoring & norms copied, layer_logits remapped, gamma reset
    m_pt = _make_tiny_eg2()
    snap_pt = _populate_distinct_head_weights(m_pt.head)
    info_pt = configure_leverA_architecture(m_pt, per_type_scalar_mix=True)
    inv_pt = info_pt["head_tensor_transfer"]
    copied_p, remapped_p, reset_p = set(inv_pt["copied"]), set(inv_pt["remapped"]), set(inv_pt["reset"])
    assert copied_p | remapped_p | reset_p == {n for n, _ in m_pt.head.named_parameters()}
    assert copied_p.isdisjoint(remapped_p) and copied_p.isdisjoint(reset_p) and remapped_p.isdisjoint(reset_p)
    assert remapped_p == {"scalar_mix.layer_logits"}
    assert reset_p == {"scalar_mix.gamma"}
    assert "q_proj.weight" in copied_p and "sab.qkv.weight" in copied_p and "lin_readout.weight" in copied_p
    assert torch.allclose(m_pt.head.q_proj.weight, snap_pt["q_proj.weight"], atol=0.0)
    assert torch.allclose(m_pt.head.sab.qkv.weight, snap_pt["sab.qkv.weight"], atol=0.0)
    for row_idx in range(3):
        assert torch.allclose(m_pt.head.scalar_mix.layer_logits[row_idx], snap_pt["scalar_mix.layer_logits"], atol=0.0)
    assert torch.allclose(m_pt.head.scalar_mix.gamma, torch.ones(3), atol=0.0)

    # 4. Width-only override: width-dependent tensors reset, scalar_mix & shape-compatible params copied
    m_w = _make_tiny_eg2()
    snap_w = _populate_distinct_head_weights(m_w.head)
    info_w = configure_leverA_architecture(m_w, head_width=48)
    inv_w = info_w["head_tensor_transfer"]
    copied_w, remapped_w, reset_w = set(inv_w["copied"]), set(inv_w["remapped"]), set(inv_w["reset"])
    assert copied_w | remapped_w | reset_w == {n for n, _ in m_w.head.named_parameters()}
    assert copied_w.isdisjoint(remapped_w) and copied_w.isdisjoint(reset_w) and remapped_w.isdisjoint(reset_w)
    assert remapped_w == set()
    for expected_reset in ("q_proj.weight", "o_proj.weight", "rank_mlp.0.weight", "sab.qkv.weight", "lin_norm.weight", "lin_readout.weight"):
        assert expected_reset in reset_w
    for expected_copied in ("span_pool.q_query", "log_scale", "scalar_mix.norms.0.weight", "scalar_mix.layer_logits", "scalar_mix.gamma"):
        assert expected_copied in copied_w
        assert torch.allclose(dict(m_w.head.named_parameters())[expected_copied], snap_w[expected_copied], atol=0.0)
