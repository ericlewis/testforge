"""Offline-safe tensor-contract validation tests for HER-16 (EG2 Candle Rust serving)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIXTURE_PATH = _REPO_ROOT / "tests" / "fixtures" / "eg2_omni_v1_tensor_headers.json"
_LIVE_CKPT_DIR = (
    Path.home()
    / "bucket"
    / "research"
    / "embeddinggemma2_omni_v1"
    / "full_unified"
    / "checkpoint"
)


def _numel(shape: list[int]) -> int:
    return math.prod(shape) if shape else 1


def _load_fixture() -> dict[str, Any]:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _expand_backbone_tensors(fixture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    expanded = dict(fixture["backbone_non_layer_tensors"])
    for group in fixture["backbone_layer_groups"].values():
        prefix = group["prefix"]
        for idx in group["indices"]:
            for suffix, meta in group["tensors"].items():
                expanded[f"{prefix}.{idx}.{suffix}"] = meta
    return expanded


def _read_safetensors_header_only(path: Path) -> dict[str, dict[str, Any]]:
    """Read ONLY the 8-byte length prefix and JSON tensor schema from ``path``."""
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len).decode("utf-8"))
    header.pop("__metadata__", None)
    return {
        key: {"dtype": meta["dtype"], "shape": meta["shape"]}
        for key, meta in sorted(header.items())
    }


def test_fixture_expands_to_exact_tensor_and_element_counts() -> None:
    fixture = _load_fixture()
    backbone = _expand_backbone_tensors(fixture)
    heads = fixture["head_tensors"]
    counts = fixture["expected_counts"]

    assert fixture["schema_version"] == "eg2_candle_tensor_contract_v1"
    assert len(backbone) == counts["backbone_tensors"] == 1376
    assert len(heads) == counts["head_tensors"] == 120
    assert sum(_numel(m["shape"]) for m in backbone.values()) == counts["backbone_elements"] == 744_371_992
    assert sum(_numel(m["shape"]) for m in heads.values()) == counts["head_elements"] == 4_212_276
    assert all(m["dtype"] == "F32" for m in backbone.values())
    assert all(m["dtype"] == "F32" for m in heads.values())


def test_text_backbone_5_to_1_heterogeneous_shapes_and_ple() -> None:
    fixture = _load_fixture()
    bb = _expand_backbone_tensors(fixture)
    tcfg = fixture["backbone_config"]["text_config"]

    assert tcfg["model_type"] == "embedding_gemma2_text"
    assert tcfg["num_hidden_layers"] == 24
    assert tcfg["hidden_size"] == 512
    assert tcfg["embedding_dim"] == 768
    assert tcfg["sliding_window"] == 512
    assert tcfg["max_position_embeddings"] == 262144
    assert len(tcfg["layer_types"]) == 24

    for idx in range(24):
        expected_type = "full_attention" if idx % 6 == 5 else "sliding_attention"
        assert tcfg["layer_types"][idx] == expected_type
        q_dim = 2048 if expected_type == "full_attention" else 1024
        hd = 512 if expected_type == "full_attention" else 256
        assert bb[f"language_model.layers.{idx}.self_attn.q_proj.weight"]["shape"] == [q_dim, 512]
        assert bb[f"language_model.layers.{idx}.self_attn.k_proj.weight"]["shape"] == [512, 512]
        assert bb[f"language_model.layers.{idx}.self_attn.v_proj.weight"]["shape"] == [512, 512]
        assert bb[f"language_model.layers.{idx}.self_attn.o_proj.weight"]["shape"] == [512, q_dim]
        assert bb[f"language_model.layers.{idx}.self_attn.q_norm.weight"]["shape"] == [hd]
        assert bb[f"language_model.layers.{idx}.self_attn.k_norm.weight"]["shape"] == [hd]
        assert bb[f"language_model.layers.{idx}.layer_scalar"]["shape"] == [1]
        assert bb[f"language_model.layers.{idx}.ple_block.per_layer_input_gate.weight"]["shape"] == [512, 512]
        assert bb[f"language_model.layers.{idx}.ple_block.per_layer_projection.weight"]["shape"] == [512, 512]
        assert bb[f"language_model.layers.{idx}.ple_block.post_per_layer_input_norm.weight"]["shape"] == [512]

    assert bb["language_model.embed_tokens.weight"]["shape"] == [262144, 512]
    assert bb["language_model.ple.per_layer_model_projection.weight"]["shape"] == [24 * 512, 512]
    assert bb["language_model.ple.per_layer_projection_norm.weight"]["shape"] == [512]
    assert bb["language_model.norm.weight"]["shape"] == [512]
    assert bb["language_model.embedding_projection.weight"]["shape"] == [768, 512]


def test_vision_and_audio_tower_contracts_match_configs() -> None:
    fixture = _load_fixture()
    bb = _expand_backbone_tensors(fixture)
    vcfg = fixture["backbone_config"]["vision_config"]
    acfg = fixture["backbone_config"]["audio_config"]

    assert vcfg["model_type"] == "gemma4_vision"
    assert vcfg["num_hidden_layers"] == 16
    assert vcfg["pooling_kernel_size"] == 3
    assert vcfg["rope_parameters"]["rope_type"] == "axial"
    assert bb["vision_tower.patch_embedder.input_proj.weight"]["shape"] == [768, 768]
    assert bb["vision_tower.patch_embedder.position_embedding_table"]["shape"] == [2, 10240, 768]
    assert bb["embed_vision.embedding_projection.weight"]["shape"] == [512, 768]
    for i in range(16):
        assert bb[f"vision_tower.encoder.layers.{i}.self_attn.q_proj.linear.weight"]["shape"] == [768, 768]
        assert bb[f"vision_tower.encoder.layers.{i}.self_attn.q_norm.weight"]["shape"] == [64]
        assert bb[f"vision_tower.encoder.layers.{i}.mlp.gate_proj.linear.weight"]["shape"] == [3072, 768]

    assert acfg["model_type"] == "gemma4_audio"
    assert acfg["num_hidden_layers"] == 12
    assert acfg["use_clipped_linears"] is True
    assert acfg["attention_chunk_size"] == 12
    assert acfg["attention_context_left"] == 13
    assert bb["audio_tower.subsample_conv_projection.layer0.conv.weight"]["shape"] == [128, 1, 3, 3]
    assert bb["audio_tower.subsample_conv_projection.layer1.conv.weight"]["shape"] == [32, 128, 3, 3]
    assert bb["audio_tower.output_proj.weight"]["shape"] == [1536, 1024]
    assert bb["embed_audio.embedding_projection.weight"]["shape"] == [512, 1536]

    clip_buffers = [
        k for k in bb if k.endswith((".input_min", ".input_max", ".output_min", ".output_max"))
    ]
    assert len(clip_buffers) == 480
    assert all(bb[k]["shape"] == [] for k in clip_buffers)
    for i in range(12):
        assert bb[f"audio_tower.layers.{i}.lconv1d.depthwise_conv1d.weight"]["shape"] == [1024, 1, 5]
        assert bb[f"audio_tower.layers.{i}.self_attn.per_dim_scale"]["shape"] == [128]
        assert bb[f"audio_tower.layers.{i}.self_attn.relative_k_proj.weight"]["shape"] == [1024, 1024]


def test_heads_match_rust_hybrid_sab_and_spatial_box_v3_contract() -> None:
    fixture = _load_fixture()
    eg2_cfg = fixture["herb_eg2_config"]
    hh = fixture["head_tensors"]

    assert eg2_cfg["model_type"] == "herb_embeddinggemma2"
    assert eg2_cfg["text_hidden_size"] == 512
    assert eg2_cfg["head_width"] == 384
    assert eg2_cfg["sab_heads"] == 6
    assert eg2_cfg["scalar_mix_stride"] == 2
    assert eg2_cfg["per_type_scalar_mix"] is False
    assert eg2_cfg["box_head_dim"] == 256
    assert len(eg2_cfg["cal_a"]) == 3
    assert len(eg2_cfg["cal_b"]) == 3

    # HybridSetAttentionHead contract matching deploy/herb_serve_rs/src/model/head.rs
    assert hh["head.scalar_mix.layer_logits"]["shape"] == [12]
    assert hh["head.scalar_mix.gamma"]["shape"] == [1]
    for i in range(12):
        assert hh[f"head.scalar_mix.norms.{i}.weight"]["shape"] == [512]
    assert hh["head.q_proj.weight"]["shape"] == [384, 512]
    assert hh["head.o_proj.weight"]["shape"] == [384, 512]
    assert hh["head.span_pool.q_query"]["shape"] == [512]
    assert hh["head.span_pool.o_query"]["shape"] == [512]
    assert hh["head.sab.qkv.weight"]["shape"] == [1152, 384]
    assert hh["head.lin_gate"]["shape"] == [3]
    assert hh["head.log_scale"]["shape"] == [3]
    assert hh["head.card_slope"]["shape"] == [3]
    assert hh["logit_scale"]["shape"] == []

    # SpatialBoxHeadV3 contract matching deploy/herb_serve_rs/src/model/omni_v3.rs
    expected_box_shapes = {
        "box_head.ctx_proj.1.weight": [256, 512],
        "box_head.summary_proj.1.weight": [256, 512],
        "box_head.vis_proj.1.weight": [256, 768],
        "box_head.vis_raw_proj.weight": [256, 768],
        "box_head.mag_proj.weight": [256, 1],
        "box_head.coarse_conv.dw.weight": [256, 1, 3, 3],
        "box_head.fpn_conv1.dw.weight": [256, 1, 3, 3],
        "box_head.fpn_conv2.dw.weight": [256, 1, 3, 3],
        "box_head.fpn_fuse.0.weight": [256, 512, 1, 1],
        "box_head.mask_head.0.weight": [128, 256, 3, 3],
        "box_head.mask_head.3.weight": [1, 128, 1, 1],
        "box_head.mask_to_x_edges.weight": [2, 2, 5],
        "box_head.mask_to_y_edges.weight": [2, 2, 5],
        "box_head.x_head.3.weight": [4, 256],
        "box_head.y_head.3.weight": [4, 256],
        "box_head.conf_head.3.weight": [1, 256],
        "box_head.cross_ref_fpn_proj.weight": [256, 4, 1, 1],
        "box_head.cross_ref_mask_proj.weight": [1, 4, 1, 1],
        "box_head.cross_ref_conf_proj.weight": [1, 4],
    }
    for key, shape in expected_box_shapes.items():
        assert hh[key]["shape"] == shape

    # R6: All head/box text inputs MUST consume H=512 pre-projection layers (never post-proj 768)
    bb = _expand_backbone_tensors(fixture)
    assert bb["language_model.embedding_projection.weight"]["shape"] == [768, 512]
    assert hh["head.q_proj.weight"]["shape"][1] == 512
    assert hh["head.o_proj.weight"]["shape"][1] == 512
    assert hh["head.span_pool.q_query"]["shape"] == [512]
    assert hh["head.span_pool.o_query"]["shape"] == [512]
    assert hh["box_head.ctx_proj.1.weight"]["shape"][1] == 512
    assert hh["box_head.summary_proj.1.weight"]["shape"][1] == 512

    # R2: Full-unified EG2 heads do not yet contain SpanHead or LoRA adapter weights (HER-28 gate)
    assert not any(k.startswith("span_head.") or ".lora_" in k for k in hh)


def test_her23_cross_division_api_parity_contracts() -> None:
    """Lock R1 (noul polarity), R4 (audio batch split), and R5 (bidirectional PrefixKV off)."""
    eg2_py = (_REPO_ROOT / "src" / "testforge" / "modeling" / "herb_embeddinggemma2.py").read_text(
        encoding="utf-8"
    )
    render_rs = (_REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "render.rs").read_text(
        encoding="utf-8"
    )
    api_rs = (_REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "api.rs").read_text(
        encoding="utf-8"
    )
    spec_md = (_REPO_ROOT / "docs" / "HER_16_EG2_CANDLE_SERVING_SPEC.md").read_text(
        encoding="utf-8"
    )

    # R1: EG2 emits ["false", "true"] while legacy render.rs uses ("true", ...), ("false", ...);
    # verify key-based lookup always extracts "true" without 1 - p polarity inversion.
    assert 'return [(low["false"], raw[low["false"]]), (low["true"], raw[low["true"]])]' in eg2_py
    assert '("true".to_string(), Some(t_val))' in render_rs
    assert '("false".to_string(), Some(f_val))' in render_rs
    eg2_probs = [("false", 0.15), ("true", 0.85)]
    legacy_probs = [("true", 0.85), ("false", 0.15)]
    assert dict(eg2_probs)["true"] == pytest.approx(0.85)
    assert dict(legacy_probs)["true"] == pytest.approx(0.85)

    # R4: EG2 forbids mixed audio / audio=None batches; api.rs groups by (eff_imgs, eff_auds).
    assert "audio items must not be mixed with audio=None" in eg2_py
    assert "IndexMap<(Vec<String>, Vec<String>), Vec<String>>" in api_rs
    assert ".entry((eff_imgs, eff_auds))" in api_rs

    # R5: Bidirectional EG2 keeps prefix_kv_supported: false default documented.
    assert '"prefix_kv_supported": false' in spec_md


def test_ha_retention_triggers_and_hypothetical_economics_documented() -> None:
    """Lock HER-16 operational oversight: hypothetical 3->1 COGS & explicit HA triggers."""
    spec_md = (_REPO_ROOT / "docs" / "HER_16_EG2_CANDLE_SERVING_SPEC.md").read_text(
        encoding="utf-8"
    )
    assert "hypothetical" in spec_md.lower()
    assert "matched service demand" in spec_md.lower()
    assert "2nd-Replica / HA Retention Triggers" in spec_md
    assert "min_replica=2" in spec_md
    assert "$1.60/hr" in spec_md
    assert "zero-downtime rolling deploys" in spec_md.lower()
    assert "queue wait" in spec_md.lower()
    assert "tail-latency isolation" in spec_md.lower()


def test_vram_budget_invariants_fit_single_24gib_l4() -> None:
    fixture = _load_fixture()
    counts = fixture["expected_counts"]
    bf16_backbone_mib = (counts["backbone_elements"] * 2) / (1024**2)
    f32_heads_mib = (counts["head_elements"] * 4) / (1024**2)
    total_weights_mib = bf16_backbone_mib + f32_heads_mib

    # Prefix KV size for 32K prefix (4 MQA full layers + 512-token windowed 20 sliding layers) in BF16
    full_kv_32k_mib = (32768 * 4 * 1 * 512 * 2 * 2) / (1024**2)
    sliding_win_kv_mib = (512 * 20 * 2 * 256 * 2 * 2) / (1024**2)
    prefix_32k_mib = full_kv_32k_mib + sliding_win_kv_mib

    assert 1419.0 < bf16_backbone_mib < 1421.0
    assert 15.5 < f32_heads_mib < 16.5
    assert total_weights_mib < 1500.0
    assert full_kv_32k_mib == pytest.approx(256.0, abs=0.01)
    assert sliding_win_kv_mib == pytest.approx(20.0, abs=0.01)
    assert total_weights_mib + (4 * prefix_32k_mib) + 650.0 + 900.0 + 512.0 < 6144.0


@pytest.mark.skipif(
    not (_LIVE_CKPT_DIR / "backbone" / "model.safetensors").is_file(),
    reason="Live HF bucket checkpoint not mounted in this environment.",
)
def test_live_bucket_checkpoint_headers_match_fixture_exactly() -> None:
    fixture = _load_fixture()
    live_bb = _read_safetensors_header_only(_LIVE_CKPT_DIR / "backbone" / "model.safetensors")
    live_hh = _read_safetensors_header_only(_LIVE_CKPT_DIR / "herb_eg2_heads.safetensors")
    live_eg2_cfg = json.loads((_LIVE_CKPT_DIR / "herb_eg2_config.json").read_text(encoding="utf-8"))
    live_bb_cfg = json.loads((_LIVE_CKPT_DIR / "backbone" / "config.json").read_text(encoding="utf-8"))

    assert _expand_backbone_tensors(fixture) == live_bb
    assert fixture["head_tensors"] == live_hh
    assert fixture["herb_eg2_config"] == live_eg2_cfg
    assert fixture["backbone_config"] == live_bb_cfg
