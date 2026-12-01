"""Unit tests for `testforge.modeling.herb_foundation` (arch, Rust parity, LoRA, FP8, tree isolation)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
from testforge.modeling.herb_foundation import (
    HERB_FOUNDATION_TIERS,
    HERB_SPECIAL_TOKENS,
    HerbFoundationConfig,
    HerbFoundationForDecisions,
    HerbFoundationForMaskedLM,
    HerbFoundationModel,
    assemble_system_one_ids,
    export_herb_bundle,
    has_flash_attn_varlen,
    load_herb_bundle,
)
from testforge.modeling.herb_omni_v3 import modality_lora_context
from testforge.modeling.sequence import build_prefix_tree_sequence
from testforge.modeling.span_head import task_lora_context
from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups


def _tiny_config(**overrides) -> HerbFoundationConfig:
    defaults = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,  # 2:1 GQA
        head_dim=16,
        attention_windows=[4, 4, None, 4, 4, None],
        rope_theta=[10000.0, 10000.0, 2560000.0, 10000.0, 10000.0, 2560000.0],
        max_position_embeddings=512,
        head_width=32,
        sab_heads=4,
        sab_ffn=64,
        scalar_mix_stride=2,
        use_scalar_mix=True,
        per_type_scalar_mix=True,
    )
    defaults.update(overrides)
    return HerbFoundationConfig(**defaults)


def _reference_layer_forward(model: HerbFoundationModel, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[int, torch.Tensor]:
    """Standalone reference matching `deploy/herb_serve_rs/scripts/verify_parity.py` (with GQA)."""
    cfg = model.config
    x = model.embed_tokens(input_ids).float()
    b, s = input_ids.shape
    valid = attention_mask.bool()
    pad_mask = valid[:, None, None, :] & valid[:, None, :, None]
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    captured: dict[int, torch.Tensor] = {}

    def _rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * w.float()

    def _rope(t: torch.Tensor, theta: float) -> torch.Tensor:
        d = cfg.head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        pos = torch.arange(s, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        x1, x2 = t[..., : d // 2], t[..., d // 2 :]
        return t * cos + torch.cat([-x2, x1], dim=-1) * sin

    for i, layer in enumerate(model.layers):
        res = x
        h = _rms(x, layer.input_layernorm.weight)
        q = F.linear(h, layer.self_attn.q_proj.weight.float()).view(b, s, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(h, layer.self_attn.k_proj.weight.float()).view(b, s, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(h, layer.self_attn.v_proj.weight.float()).view(b, s, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        theta = cfg.rope_theta[i]
        q, k = _rope(q, theta), _rope(k, theta)
        if n_rep > 1:
            k = k[:, :, None, :, :].expand(b, cfg.num_key_value_heads, n_rep, s, cfg.head_dim).reshape(b, cfg.num_attention_heads, s, cfg.head_dim)
            v = v[:, :, None, :, :].expand(b, cfg.num_key_value_heads, n_rep, s, cfg.head_dim).reshape(b, cfg.num_attention_heads, s, cfg.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(cfg.head_dim)
        m = pad_mask
        w = cfg.attention_windows[i]
        if w is not None:
            m = m & torch.ones((s, s), dtype=torch.bool).tril(w).triu(-w)[None, None, :, :]
        eye = torch.eye(s, dtype=torch.bool).view(1, 1, s, s)
        m = m | ((~m.any(dim=-1, keepdim=True)) & eye)
        probs = F.softmax(scores.masked_fill(~m, -1e9), dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, s, -1)
        x = res + F.linear(ctx, layer.self_attn.o_proj.weight.float())

        res = x
        h = _rms(x, layer.post_attention_layernorm.weight)
        mlp_out = F.linear(F.silu(F.linear(h, layer.mlp.gate_proj.weight.float())) * F.linear(h, layer.mlp.up_proj.weight.float()), layer.mlp.down_proj.weight.float())
        x = res + mlp_out
        if i < cfg.num_hidden_layers - 1:
            captured[i] = x.clone()

    captured[cfg.num_hidden_layers - 1] = _rms(x, model.norm.weight)
    return captured


@pytest.mark.parametrize("tier_name", list(HERB_FOUNDATION_TIERS.keys()))
def test_tier_configs_exact_param_counts_and_rust_keys(tier_name: str) -> None:
    """Verify exact backbone/head/total param counts and Rust UltrabertBackbone state_dict keys."""
    spec = HERB_FOUNDATION_TIERS[tier_name]
    cfg = HerbFoundationConfig.from_tier(tier_name)

    assert cfg.vocab_size == HERB_SPECIAL_TOKENS["vocab_size"] == 49152
    assert cfg.bos_token_id == 0
    assert cfg.pad_token_id == 0
    assert cfg.sep_token_id == 15
    assert cfg.mask_token_id == 16
    assert len(cfg.attention_windows) == cfg.num_hidden_layers
    assert len(cfg.rope_theta) == cfg.num_hidden_layers
    assert cfg.attention_windows[0:3] == [128, 128, None]
    assert cfg.rope_theta[0:3] == [10000.0, 10000.0, 2560000.0]

    # Formula verification without allocating 500M tensors unnecessarily; also instantiate on meta device
    with torch.device("meta"):
        model = HerbFoundationForDecisions(cfg)

    bb_params = sum(p.numel() for p in model.backbone.parameters())
    embed_params = model.backbone.embed_tokens.weight.numel()
    non_embed_params = bb_params - embed_params
    head_params = sum(p.numel() for p in model.head.parameters())

    assert bb_params == spec["backbone_params_exact"]
    assert non_embed_params == spec["non_embedding_params_exact"]
    assert head_params == spec["head_params_exact"]
    assert bb_params + head_params == spec["total_params_exact"]

    # Backbone state_dict keys must match Rust UltrabertBackbone::load 1:1 (zero persistent RoPE buffers)
    bb_keys = set(model.backbone.state_dict().keys())
    expected_keys = {"embed_tokens.weight", "norm.weight"}
    for i in range(cfg.num_hidden_layers):
        expected_keys.update(
            {
                f"layers.{i}.input_layernorm.weight",
                f"layers.{i}.post_attention_layernorm.weight",
                f"layers.{i}.self_attn.q_proj.weight",
                f"layers.{i}.self_attn.k_proj.weight",
                f"layers.{i}.self_attn.v_proj.weight",
                f"layers.{i}.self_attn.o_proj.weight",
                f"layers.{i}.mlp.gate_proj.weight",
                f"layers.{i}.mlp.up_proj.weight",
                f"layers.{i}.mlp.down_proj.weight",
            }
        )
    assert bb_keys == expected_keys

    # If configs/herb_foundation_tiers.json exists in workspace, verify exact parity with JSON source-of-truth
    tiers_json_path = Path(__file__).resolve().parents[1] / "configs" / "herb_foundation_tiers.json"
    if tiers_json_path.is_file():
        disk_tiers = json.loads(tiers_json_path.read_text(encoding="utf-8"))["tiers"]
        for k in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "head_width",
            "sab_heads",
            "sab_ffn",
            "scalar_mix_stride",
            "backbone_params_exact",
            "non_embedding_params_exact",
            "head_params_exact",
            "total_params_exact",
        ):
            assert spec[k] == disk_tiers[tier_name][k]


def test_backbone_reference_parity_padding_invariance_and_packed_equivalence() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = HerbFoundationModel(cfg).eval()

    input_ids = torch.tensor(
        [
            [0, 12, 23, 15, 34, 45, 56, 67, 78, 89, 10],
            [0, 19, 28, 15, 37, 46, 55, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        ref_taps = _reference_layer_forward(model, input_ids, attn_mask)
        out = model(input_ids, attention_mask=attn_mask, selected_layer_indices=list(range(cfg.num_hidden_layers)))

    for idx in range(cfg.num_hidden_layers):
        diff = (out["layer_taps"][idx][:1] - ref_taps[idx][:1]).abs().max().item()
        assert diff < 1e-5, f"Layer {idx} unpadded mismatch vs reference: {diff}"
        diff_padded = (out["layer_taps"][idx][1, :7] - ref_taps[idx][1, :7]).abs().max().item()
        assert diff_padded < 1e-5, f"Layer {idx} padded-row valid slice mismatch: {diff_padded}"

    # Padding invariance: changing padded token IDs must not affect valid tokens [1, :7]
    input_ids_mod = input_ids.clone()
    input_ids_mod[1, 7:] = 99
    with torch.no_grad():
        out_mod = model(input_ids_mod, attention_mask=attn_mask)
    assert (out["last_hidden_state"][1, :7] - out_mod["last_hidden_state"][1, :7]).abs().max().item() < 1e-6

    # Packed varlen equivalence vs padded 2D SDPA
    packed_ids = torch.cat([input_ids[0, :11], input_ids[1, :7]], dim=0)
    cu_seqlens = torch.tensor([0, 11, 18], dtype=torch.int32)
    with torch.no_grad():
        packed_out = model.forward_packed(
            packed_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=11,
            selected_layer_indices=list(range(cfg.num_hidden_layers)),
            use_flash_attn=False,
        )
    assert (packed_out["last_hidden_state"][:11] - out["last_hidden_state"][0, :11]).abs().max().item() < 1e-5
    assert (packed_out["last_hidden_state"][11:18] - out["last_hidden_state"][1, :7]).abs().max().item() < 1e-5


@pytest.mark.skipif(not has_flash_attn_varlen(), reason="CUDA FlashAttention-2 varlen not installed")
def test_cuda_flash_attn_varlen_vs_sdpa_parity() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(hidden_size=128, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    model = HerbFoundationModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    s0 = torch.randint(1, 250, (17,), device="cuda")
    s1 = torch.randint(1, 250, (9,), device="cuda")
    packed_ids = torch.cat([s0, s1], dim=0)
    cu_seqlens = torch.tensor([0, 17, 26], device="cuda", dtype=torch.int32)

    padded_ids = torch.zeros((2, 17), device="cuda", dtype=torch.long)
    padded_ids[0, :17] = s0
    padded_ids[1, :9] = s1
    attn_mask = torch.zeros((2, 17), device="cuda", dtype=torch.long)
    attn_mask[0, :17] = 1
    attn_mask[1, :9] = 1

    with torch.no_grad():
        fa_out = model.forward_packed(packed_ids, cu_seqlens=cu_seqlens, max_seqlen=17, use_flash_attn=True)
        sdpa_out = model(padded_ids, attention_mask=attn_mask)

    diff0 = (fa_out["last_hidden_state"][:17] - sdpa_out["last_hidden_state"][0, :17]).float().abs().max().item()
    diff1 = (fa_out["last_hidden_state"][17:26] - sdpa_out["last_hidden_state"][1, :9]).float().abs().max().item()
    assert diff0 < 2e-2, f"CUDA FA2 varlen seq0 drift: {diff0}"
    assert diff1 < 2e-2, f"CUDA FA2 varlen seq1 drift: {diff1}"


def test_prefix_tree_zero_choice_flip_rate_and_score_order_awareness() -> None:
    torch.manual_seed(13)
    cfg = _tiny_config()
    model = HerbFoundationForDecisions(cfg).eval()

    state_ids = [20, 21, 22, 23, 24, 25]
    q_ids = [30, 31, 32]
    opt_ids = [[40, 41], [50, 51, 52], [60, 61], [70, 71, 72]]

    seq_base = build_prefix_tree_sequence(
        state_ids=state_ids,
        question_ids_list=[q_ids],
        option_ids_nested=[opt_ids],
        max_seq_len=128,
        pad_multiple=16,
        bos_token_id=HERB_SPECIAL_TOKENS["bos_token_id"],
        sep_token_id=HERB_SPECIAL_TOKENS["sep_token_id"],
    )
    with torch.no_grad():
        choice_base = model.forward_tree_sequence(seq_base, [TYPE_CHOICE], local_window_radius=4)[0]

    # Choice must have exact 0.0% flip rate across permutations
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(4, generator=g).tolist()
        inv_perm = [perm.index(i) for i in range(4)]
        seq_perm = build_prefix_tree_sequence(
            state_ids=state_ids,
            question_ids_list=[q_ids],
            option_ids_nested=[[opt_ids[i] for i in perm]],
            max_seq_len=128,
            pad_multiple=16,
            bos_token_id=HERB_SPECIAL_TOKENS["bos_token_id"],
            sep_token_id=HERB_SPECIAL_TOKENS["sep_token_id"],
        )
        with torch.no_grad():
            choice_perm = model.forward_tree_sequence(seq_perm, [TYPE_CHOICE], local_window_radius=4)[0]
        restored = choice_perm[inv_perm]
        assert (choice_base - restored).abs().max().item() < 1e-4
        assert int(choice_base.argmax()) == int(restored.argmax())

    # Score MUST be order-aware (rank_gate active)
    with torch.no_grad():
        score_base = model.forward_tree_sequence(seq_base, [TYPE_SCORE], local_window_radius=4)[0]
        seq_rev = build_prefix_tree_sequence(
            state_ids=state_ids,
            question_ids_list=[q_ids],
            option_ids_nested=[list(reversed(opt_ids))],
            max_seq_len=128,
            pad_multiple=16,
            bos_token_id=HERB_SPECIAL_TOKENS["bos_token_id"],
            sep_token_id=HERB_SPECIAL_TOKENS["sep_token_id"],
        )
        score_rev = model.forward_tree_sequence(seq_rev, [TYPE_SCORE], local_window_radius=4)[0][[3, 2, 1, 0]]
    assert (score_base - score_rev).abs().max().item() > 1e-4

    # Packed varlen decisions forward smoke check for noul / choice / score
    a0 = assemble_system_one_ids(state_ids, q_ids, opt_ids[:2])
    a1 = assemble_system_one_ids(state_ids[:3], q_ids, opt_ids[:3])
    packed_in = torch.tensor(a0["input_ids"] + a1["input_ids"], dtype=torch.long)
    cu = torch.tensor([0, len(a0["input_ids"]), len(a0["input_ids"]) + len(a1["input_ids"])], dtype=torch.int32)
    with torch.no_grad():
        packed_logits = model.forward_packed_decisions(
            packed_in,
            cu,
            max_seqlen=max(len(a0["input_ids"]), len(a1["input_ids"])),
            q_spans=[a0["q_span"], a1["q_span"]],
            o_spans_list=[a0["o_spans"], a1["o_spans"]],
            q_types=[TYPE_NOUL, TYPE_SCORE],
            use_flash_attn=False,
        )
    assert packed_logits.shape == (2, 3)
    assert torch.isfinite(packed_logits[:, :2]).all()


def test_mlm_pretrain_forward_backward_and_special_tokens() -> None:
    torch.manual_seed(19)
    cfg = _tiny_config()
    mlm = HerbFoundationForMaskedLM(cfg)
    assembled = assemble_system_one_ids(
        state_ids=[20, 21, 22, 23, 24, 25],
        question_ids=[30, 31],
        option_ids_list=[[40], [41]],
        max_seq_len=12,
    )
    assert assembled["input_ids"][0] == HERB_SPECIAL_TOKENS["bos_token_id"] == 0
    assert HERB_SPECIAL_TOKENS["sep_token_id"] == 15 in assembled["input_ids"]
    assert assembled["truncated_state_tokens"] == 2  # 1(BOS) + 4(state) + 3(sep+q) + 4(2*(sep+o)) = 12

    ids = torch.tensor([assembled["input_ids"]], dtype=torch.long)
    labels = torch.full_like(ids, -100)
    labels[0, 2] = ids[0, 2]
    ids[0, 2] = cfg.mask_token_id

    out = mlm(ids, attention_mask=torch.ones_like(ids), labels=labels)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert mlm.cls.weight.grad is not None and torch.isfinite(mlm.cls.weight.grad).all()


def test_task_lora_modality_lora_zero_off_adapter_diff_and_span_head() -> None:
    torch.manual_seed(23)
    cfg = _tiny_config()
    model = HerbFoundationForDecisions(cfg, with_span_head=True, span_proj_dim=32, max_span_tokens=16).eval()
    ids = torch.randint(1, 250, (2, 12))
    mask = torch.ones_like(ids)

    with torch.no_grad():
        base_out = model.backbone(ids, attention_mask=mask)["last_hidden_state"]

    # 1. TaskLoRA zero diff when adapter_name=None
    wrapped_task = model.attach_task_lora(adapter_names=("ner", "router"), rank=4, alpha=8.0)
    assert len(wrapped_task) == cfg.num_hidden_layers * 7
    with torch.no_grad():
        for layer in model.backbone.layers:
            layer.self_attn.q_proj.lora_B["ner"].fill_(0.05)
        with task_lora_context(None):
            off_out = model.backbone(ids, attention_mask=mask)["last_hidden_state"]
        with task_lora_context("ner"):
            on_out = model.backbone(ids, attention_mask=mask)["last_hidden_state"]
        span_res = model.forward_span(ids, attention_mask=mask, e_labels=torch.randn(2, 3, cfg.hidden_size), adapter_name="ner")

    assert (base_out - off_out).abs().max().item() == 0.0
    assert (base_out - on_out).abs().max().item() > 1e-4
    assert span_res["pair_logits"].shape == (2, 12, 12)
    assert span_res["label_logits"].shape == (2, 12, 12, 3)
    assert span_res["present_prob"].shape == (2,)

    # 2. ModalityLoRA zero diff when active=False
    model_mm = HerbFoundationForDecisions(cfg).eval()
    with torch.no_grad():
        mm_base = model_mm.backbone(ids, attention_mask=mask)["last_hidden_state"]
    wrapped_mm = model_mm.attach_modality_lora(rank=4, alpha=8.0)
    assert len(wrapped_mm) == cfg.num_hidden_layers * 7
    with torch.no_grad():
        for m in wrapped_mm:
            m.lora_B.fill_(0.05)
        with modality_lora_context(False):
            mm_off = model_mm.backbone(ids, attention_mask=mask)["last_hidden_state"]
        with modality_lora_context(True):
            mm_on = model_mm.backbone(ids, attention_mask=mask)["last_hidden_state"]
    assert (mm_base - mm_off).abs().max().item() == 0.0
    assert (mm_base - mm_on).abs().max().item() > 1e-4


def test_export_load_scalar_rank_gate_and_fp8_quantization(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    torch.manual_seed(29)
    cfg = _tiny_config()
    model = HerbFoundationForDecisions(cfg, with_span_head=True, span_proj_dim=32, max_span_tokens=16).eval()
    model.attach_task_lora(adapter_names=("ner",), rank=4, alpha=8.0)

    # Simulate a 1-D rank_gate tensor before export; export_herb_bundle must normalize to 0-D () FP32!
    with torch.no_grad():
        model.head.rank_gate = torch.nn.Parameter(torch.tensor([0.33], dtype=torch.bfloat16))

    bf16_dir = tmp_path / "bundle_bf16"
    receipt = export_herb_bundle(
        model,
        bf16_dir,
        backbone_dtype=torch.bfloat16,
        span_adapter_modes=("ner",),
    )
    assert receipt["rank_gate_shape"] == []
    jh_sd = load_file(str(bf16_dir / "joint_head.safetensors"))
    assert jh_sd["rank_gate"].shape == ()
    assert jh_sd["rank_gate"].dtype == torch.float32
    assert float(jh_sd["rank_gate"].item()) == pytest.approx(0.33, abs=5e-3)
    assert (bf16_dir / "config.json").is_file()
    assert (bf16_dir / "joint_head_config.json").is_file()
    assert (bf16_dir / "decision_config.json").is_file()
    assert (bf16_dir / "adapters" / "span_ner.safetensors").is_file()

    # Negative check: load_herb_bundle must reject non-scalar [1] rank_gate
    bad_dir = tmp_path / "bundle_bad_gate"
    bad_dir.mkdir()
    for fn in ("config.json", "joint_head_config.json", "model.safetensors"):
        (bad_dir / fn).write_bytes((bf16_dir / fn).read_bytes())
    bad_jh = dict(jh_sd)
    bad_jh["rank_gate"] = torch.tensor([0.33], dtype=torch.float32)
    save_file(bad_jh, str(bad_dir / "joint_head.safetensors"))
    with pytest.raises(ValueError, match="Expected scalar rank_gate"):
        load_herb_bundle(bad_dir)

    # FP8 E4M3FN per-channel quantization export + dequantized round-trip
    fp8_dir = tmp_path / "bundle_fp8"
    fp8_receipt = export_herb_bundle(model, fp8_dir, backbone_dtype=torch.bfloat16, quantize="fp8")
    assert fp8_receipt["quantize"] == "fp8"
    fp8_cfg = json.loads((fp8_dir / "config.json").read_text(encoding="utf-8"))
    assert fp8_cfg["herb_quantization"]["weight_dtype"] == "float8_e4m3fn"
    assert fp8_cfg["herb_quantization"]["quantized_layers"] == cfg.num_hidden_layers * 7
    fp8_sd = load_file(str(fp8_dir / "model.safetensors"))
    assert fp8_sd["layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert fp8_sd["layers.0.self_attn.q_proj.weight_scale"].dtype == torch.float32
    assert fp8_sd["embed_tokens.weight"].dtype == torch.bfloat16

    reloaded = load_herb_bundle(fp8_dir, dtype=torch.float32).eval()
    ids = torch.randint(1, 250, (1, 8))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        h_orig = model.backbone(ids, attention_mask=mask)["last_hidden_state"].float()
        h_fp8 = reloaded.backbone(ids, attention_mask=mask)["last_hidden_state"].float()
    rel_err = float((h_orig - h_fp8).norm() / h_orig.norm().clamp_min(1e-6))
    assert rel_err < 0.08, f"FP8 E4M3FN round-trip relative error too high: {rel_err}"


def test_zero_wd_audit_and_gradient_checkpointing_parity() -> None:
    torch.manual_seed(31)
    cfg = _tiny_config()
    model = HerbFoundationForDecisions(cfg)
    groups = build_optimizer_param_groups(model, encoder_lr=1e-4, head_lr=3e-4)
    assert audit_zero_wd_names(groups) == []

    # Gradient checkpointing parity on HerbFoundationModel
    ids = torch.randint(1, 250, (2, 10))
    mask = torch.ones_like(ids)

    bb_ref = HerbFoundationModel(cfg)
    bb_ckpt = HerbFoundationModel(cfg)
    bb_ckpt.load_state_dict(bb_ref.state_dict(), strict=True)
    bb_ckpt.enable_gradient_checkpointing(True)

    bb_ref(ids, attention_mask=mask)["last_hidden_state"].sum().backward()
    bb_ckpt(ids, attention_mask=mask)["last_hidden_state"].sum().backward()

    for (n1, p1), (n2, p2) in zip(bb_ref.named_parameters(), bb_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert (p1.grad - p2.grad).abs().max().item() < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU BF16/FA2 contract tests")
def test_cuda_bf16_autocast_packed_decisions_and_fa2_varlen_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real CUDA BF16 autocast forward/backward + FA2 varlen argument contract."""
    import sys
    import types

    torch.manual_seed(37)
    cfg = _tiny_config(hidden_size=128, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    model = HerbFoundationForDecisions(cfg, with_span_head=True, span_proj_dim=32, max_span_tokens=16).to("cuda")
    model.backbone.to(dtype=torch.bfloat16)
    model.head.to(dtype=torch.float32)

    a0 = assemble_system_one_ids([20, 21, 22, 23], [30, 31], [[40], [41]])
    a1 = assemble_system_one_ids([25, 26], [32, 33], [[42], [43], [44]])
    packed_in = torch.tensor(a0["input_ids"] + a1["input_ids"], dtype=torch.long, device="cuda")
    cu = torch.tensor([0, len(a0["input_ids"]), len(a0["input_ids"]) + len(a1["input_ids"])], dtype=torch.int32, device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model.forward_packed_decisions(
            packed_in,
            cu,
            max_seqlen=max(len(a0["input_ids"]), len(a1["input_ids"])),
            q_spans=[a0["q_span"], a1["q_span"]],
            o_spans_list=[a0["o_spans"], a1["o_spans"]],
            q_types=[TYPE_NOUL, TYPE_CHOICE],
            use_flash_attn=False,
        )
    assert logits.dtype == torch.float32
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits[:, :2]).all()
    logits[:, :2].sum().backward()
    assert model.head.rank_gate.grad is None or float(model.head.rank_gate.grad.abs().item()) == 0.0
    assert model.backbone.embed_tokens.weight.grad is not None

    # Verify exact FA2 varlen call arguments (cu_seqlens, window_size=(4,4)|(-1,-1), causal=False, GQA shapes)
    recorded_calls: list[dict[str, object]] = []

    def _fake_fa2_varlen(
        q, k, v, cu_q, cu_k, max_q, max_k, *, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1)
    ):
        recorded_calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "cu_dtype": cu_q.dtype,
                "max_q": max_q,
                "causal": causal,
                "window_size": window_size,
                "softmax_scale": softmax_scale,
            }
        )
        # Expand KV heads to match Q for dummy output shape
        n_rep = q.shape[1] // k.shape[1]
        v_rep = v[:, :, None, :].expand(v.shape[0], k.shape[1], n_rep, v.shape[2]).reshape(q.shape)
        return v_rep.clone()

    fake_fa2_mod = types.SimpleNamespace(flash_attn_varlen_func=_fake_fa2_varlen)
    monkeypatch.setitem(sys.modules, "flash_attn", fake_fa2_mod)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = model.backbone.forward_packed(packed_in, cu_seqlens=cu, max_seqlen=max(len(a0["input_ids"]), len(a1["input_ids"])), use_flash_attn=True)

    assert len(recorded_calls) == cfg.num_hidden_layers
    assert [c["window_size"] for c in recorded_calls] == [(4, 4), (4, 4), (-1, -1), (4, 4), (4, 4), (-1, -1)]
    assert all(c["causal"] is False for c in recorded_calls)
    assert all(c["q_shape"] == (packed_in.numel(), 4, 32) for c in recorded_calls)
    assert all(c["k_shape"] == (packed_in.numel(), 2, 32) for c in recorded_calls)
    assert all(c["cu_dtype"] == torch.int32 for c in recorded_calls)

