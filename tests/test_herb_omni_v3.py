"""Unit tests for Herb-Omni v3 ("No-Bridge" Early-Fusion) architecture.

Proves all Founder Charter (#132) and Candle Serving Co-Design (#136) invariants
on CPU with deterministic mini UltraBERT-style RoPE transformers:
  1. Backward-compatible config (`fusion_mode` defaults to `"bridge"`; Omni v3
     forbids `has_vision_fusion` / `has_audio_fusion`).
  2. ContextVar-gated Modality LoRA: exact `0.000000` text-only parity,
     `merge_modality_lora()` equivalence `< 1e-5`, flat Candle safetensors keys
     across dynamic `num_hidden_layers`, per-sample tensor gates, and env merge.
  3. Inline `<asset>` span injection (`splice_inline_media_embeds`): multi-image
     cross-reference (`<shelf_liquids>` + `<water_molecule>` + `<jev_ph>`),
     prefix fallback, exact `(start, end, content_start, content_end, hp, wp,
     hg, wg)` tracking, Candle `inline_spans_candle`, and gradient flow.
  4. Bridge-free `SpatialBoxHeadV3`: forward shapes, strict box-order & bounds
     invariants, full gradient flow, and multi-image cross-ref localization
     through bidirectional UltraBERT with zero cross-image adapters.
  5. Shared-state block-diagonal multi-question packing (`6q`): structural mask
     invariants, exact `1q` vs packed `Kq` transformer equivalence under RoPE +
     sliding-window attention, strict `0.000000` sibling isolation, and Candle
     `<= 1024` dense SDPA vs `> 1024` `MediaContextCache` + FA2 `varlen` routing.
"""

from __future__ import annotations

import copy
import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.herb_omni_v3 import (
    DEFAULT_IMAGE_TOKENS,
    DEFAULT_MODALITY_LORA_TARGETS,
    FUSION_MODE_BRIDGE,
    FUSION_MODE_EARLY_INLINE,
    HIGHRES_BOX_TOKENS,
    DashengAudioProjector,
    HerbOmniV3,
    HerbOmniV3Config,
    HerbOmniV3ForDecisions,
    MediaSpan,
    ModalityLoRAConfig,
    ModalityLoRALinear,
    NaFlexPixelShuffleProjector,
    PlaceholderSpan,
    SpatialBoxHeadV3,
    apply_sliding_window_to_mask,
    attach_modality_lora,
    box_iou_and_giou,
    build_shared_state_block_diag_mask,
    build_shared_state_position_ids,
    compute_omni_v3_token_budget,
    extract_modality_lora_state_dict,
    find_asset_placeholder_spans,
    is_modality_lora_active,
    merge_modality_lora,
    modality_lora_context,
    resolve_fusion_mode,
    select_serving_attention_path,
    splice_inline_media_embeds,
    unmerge_modality_lora,
    wrap_media_span,
)


# ---------------------------------------------------------------------------
# Lightweight UltraBERT-Compatible Mini RoPE Transformer for CPU Unit Tests
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, D]; position_ids: [B, L]
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim))
    freqs = torch.einsum("bl,d->bld", position_ids.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, D]
    cos = emb.cos().unsqueeze(1).to(dtype=q.dtype)
    sin = emb.sin().unsqueeze(1).to(dtype=q.dtype)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class _MiniSelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, local_window: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.local_window = local_window
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, position_ids)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        eff_mask: torch.Tensor | None = None
        if attention_mask is not None:
            m = attention_mask
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                m = m.unsqueeze(1)
            eff_mask = m
        if self.local_window is not None:
            win_bool = (position_ids[:, :, None] - position_ids[:, None, :]).abs() <= self.local_window
            win_bool = win_bool.unsqueeze(1)
            if eff_mask is None:
                eff_mask = win_bool
            elif eff_mask.dtype == torch.bool:
                eff_mask = eff_mask & win_bool
            else:
                eff_mask = eff_mask.masked_fill(~win_bool, float("-inf"))

        if eff_mask is not None:
            if eff_mask.dtype == torch.bool:
                scores = scores.masked_fill(~eff_mask, float("-inf"))
            else:
                scores = scores + eff_mask.to(dtype=scores.dtype)

        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(out)


class _MiniMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniUltrabertLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, local_window: int | None) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _MiniSelfAttn(hidden_size, num_heads, local_window=local_window)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = _MiniMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), position_ids, attention_mask=attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _MiniUltrabertBackbone(nn.Module):
    """Mimics `UltrabertModel` module hierarchy (`embed_tokens`, `layers.{i}.{self_attn,mlp}`)."""

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 64,
        intermediate_size: int = 96,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        attention_windows: tuple[int | None, ...] | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        if attention_windows is None:
            # Every 3rd layer global, matching UltraBERT-150M pattern
            attention_windows = tuple(None if (i + 1) % 3 == 0 else 16 for i in range(num_hidden_layers))
        self.layers = nn.ModuleList(
            [
                _MiniUltrabertLayer(hidden_size, intermediate_size, num_attention_heads, attention_windows[i])
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds
        if x.ndim == 2:
            x = x.unsqueeze(0)
        bsz, seq_len, _ = x.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0).expand(bsz, -1)
        for layer in self.layers:
            x = layer(x, position_ids=position_ids, attention_mask=attention_mask)
        return {"last_hidden_state": self.norm(x)}


def _make_mini_omni(
    *,
    num_layers: int = 4,
    hidden_size: int = 64,
    vis_dim: int = 48,
    aud_dim: int = 32,
    lora_rank: int = 8,
    lora_alpha: float = 8.0,
    box_head_dim: int = 32,
    attention_windows: tuple[int | None, ...] | None = None,
) -> tuple[HerbOmniV3, _MiniUltrabertBackbone]:
    torch.manual_seed(42)
    base_backbone = _MiniUltrabertBackbone(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=hidden_size + 32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        attention_windows=attention_windows,
    )
    untouched_copy = copy.deepcopy(base_backbone)
    cfg = HerbOmniV3Config(
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=hidden_size + 32,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        vision_hidden_size=vis_dim,
        vision_projector_hidden_size=hidden_size,
        audio_hidden_size=aud_dim,
        audio_projector_hidden_size=hidden_size,
        box_head_dim=box_head_dim,
        modality_lora=ModalityLoRAConfig(rank=lora_rank, alpha=lora_alpha),
    )
    omni = HerbOmniV3(cfg, backbone=base_backbone)
    return omni, untouched_copy


# ---------------------------------------------------------------------------
# 1. Config & Bridge Removal Tests
# ---------------------------------------------------------------------------


def test_config_defaults_and_v2_backward_compatibility() -> None:
    # Legacy v2.1 / v2.2 config without `fusion_mode` defaults to `"bridge"`.
    assert resolve_fusion_mode({}) == FUSION_MODE_BRIDGE
    assert resolve_fusion_mode({"has_vision_fusion": True}) == FUSION_MODE_BRIDGE
    assert resolve_fusion_mode({"fusion_mode": "early_inline"}) == FUSION_MODE_EARLY_INLINE

    cfg = HerbOmniV3Config()
    d = cfg.to_dict()
    assert d["fusion_mode"] == "early_inline"
    assert d["has_vision_fusion"] is False
    assert d["has_audio_fusion"] is False
    assert d["box_head_version"] == 3
    assert d["num_hidden_layers"] == 24
    assert d["default_image_tokens"] == DEFAULT_IMAGE_TOKENS == 64
    assert d["highres_box_tokens"] == HIGHRES_BOX_TOKENS == 144
    assert d["modality_lora"] == {
        "rank": 32,
        "alpha": 32.0,
        "targets": list(DEFAULT_MODALITY_LORA_TARGETS),
    }

    # Round-trip deserialization
    restored = HerbOmniV3Config.from_dict(d)
    assert restored.to_dict() == d
    assert restored.max_raw_patches_for_mode(high_res=False) == 256
    assert restored.max_raw_patches_for_mode(high_res=True) == 576

    # Early-inline mode strictly forbids cross-attention bridges
    with pytest.raises(ValueError, match="forbids cross-attention bridges"):
        HerbOmniV3Config(fusion_mode="early_inline", has_vision_fusion=True)
    with pytest.raises(ValueError, match="forbids cross-attention bridges"):
        HerbOmniV3Config(fusion_mode="early_inline", has_audio_fusion=True)

    # Alias matches training convention
    assert HerbOmniV3ForDecisions is HerbOmniV3


def test_no_bridge_modules_present() -> None:
    omni, _ = _make_mini_omni(num_layers=3)
    assert omni.vision_fusion is None
    assert omni.audio_fusion is None
    state_keys = set(omni.state_dict().keys())
    assert not any("vision_fusion" in k or "audio_fusion" in k for k in state_keys)


# ---------------------------------------------------------------------------
# 2. ContextVar-Gated Modality LoRA, Flat Candle Keys & Merge Tests
# ---------------------------------------------------------------------------


def test_flat_candle_safetensors_keys_and_dynamic_layer_count() -> None:
    for depth in (3, 6, 24):
        bb = _MiniUltrabertBackbone(
            vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=depth, num_attention_heads=4
        )
        cfg = HerbOmniV3Config(
            num_hidden_layers=depth,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=32,
            has_vision=False,
            has_audio=False,
            has_box_head=False,
            modality_lora=ModalityLoRAConfig(rank=4, alpha=4.0),
        )
        omni = HerbOmniV3(cfg, backbone=bb)
        lora_sd = extract_modality_lora_state_dict(omni)

        # 7 target projections * 2 tensors (lora_A, lora_B) * depth layers
        assert len(lora_sd) == depth * 7 * 2

        full_sd = omni.state_dict()
        for i in range(depth):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                base_k = f"backbone.layers.{i}.self_attn.{proj}.weight"
                a_k = f"backbone.layers.{i}.self_attn.{proj}.lora_A"
                b_k = f"backbone.layers.{i}.self_attn.{proj}.lora_B"
                assert base_k in full_sd
                assert a_k in lora_sd and b_k in lora_sd
                assert lora_sd[a_k].shape == (4, 32)
                assert lora_sd[b_k].shape == (32, 4)
                assert torch.all(lora_sd[b_k] == 0.0)
            for proj, in_f, out_f in (("gate_proj", 32, 48), ("up_proj", 32, 48), ("down_proj", 48, 32)):
                base_k = f"backbone.layers.{i}.mlp.{proj}.weight"
                a_k = f"backbone.layers.{i}.mlp.{proj}.lora_A"
                b_k = f"backbone.layers.{i}.mlp.{proj}.lora_B"
                assert base_k in full_sd
                assert a_k in lora_sd and b_k in lora_sd
                assert lora_sd[a_k].shape == (4, in_f)
                assert lora_sd[b_k].shape == (out_f, 4)
                assert torch.all(lora_sd[b_k] == 0.0)

        # Ensure no `.base.` nesting anywhere in state_dict keys
        assert not any(".base." in k for k in full_sd)


def test_modality_lora_zero_text_diff_and_merge_equivalence() -> None:
    omni, untouched_base = _make_mini_omni(num_layers=4, hidden_size=64, lora_rank=8, lora_alpha=16.0)
    omni.eval()
    untouched_base.eval()

    # Populate non-zero LoRA B weights so active LoRA produces a strong perturbation.
    torch.manual_seed(123)
    for mod in omni.lora_modules:
        with torch.no_grad():
            mod.lora_B.normal_(mean=0.0, std=0.15)

    input_ids = torch.randint(0, 128, (2, 14))

    # (a) Text-only (`active=False` / `has_media=False`) -> EXACT 0.000000 max abs diff!
    assert is_modality_lora_active() is False
    with torch.no_grad():
        base_out = untouched_base(input_ids=input_ids)["last_hidden_state"]
        text_only_out = omni.forward_backbone(input_ids=input_ids, has_media=False)["last_hidden_state"]
        max_text_diff = (text_only_out - base_out).abs().max().item()
    assert max_text_diff == 0.0, f"Expected exact 0.000000 text-only diff, got {max_text_diff}"

    # Verify active=True actually shifts hidden states meaningfully
    with torch.no_grad():
        gated_mm_out = omni.forward_backbone(input_ids=input_ids, has_media=True)["last_hidden_state"]
    assert (gated_mm_out - base_out).abs().max().item() > 1e-2

    # Per-sample tensor gate: row 0 text-only (0.0 diff), row 1 multimodal (matches gated active=True)
    with torch.no_grad():
        mixed_gate = torch.tensor([0.0, 1.0])
        mixed_out = omni.forward_backbone(input_ids=input_ids, has_media=mixed_gate)["last_hidden_state"]
    assert (mixed_out[0] - base_out[0]).abs().max().item() == 0.0
    assert (mixed_out[1] - gated_mm_out[1]).abs().max().item() < 1e-6

    # (b) In-place merge_modality_lora() matches gated active=True within < 1e-5
    merged_count = omni.merge_modality_lora(replace_with_linear=False)
    assert merged_count == 4 * 7
    with torch.no_grad():
        merged_out = omni.forward_backbone(input_ids=input_ids, has_media=False)["last_hidden_state"]
        merged_out_active = omni.forward_backbone(input_ids=input_ids, has_media=True)["last_hidden_state"]
    merge_diff = (merged_out - gated_mm_out).abs().max().item()
    assert merge_diff < 1e-5, f"Expected merged vs gated diff < 1e-5, got {merge_diff}"
    # Double-check merged does not double-apply when active=True
    assert (merged_out_active - merged_out).abs().max().item() == 0.0

    # Unmerge restores exact 0.000000 text-only parity (within float precision of add/sub)
    omni.unmerge_modality_lora()
    with torch.no_grad():
        restored_out = omni.forward_backbone(input_ids=input_ids, has_media=False)["last_hidden_state"]
    assert (restored_out - base_out).abs().max().item() < 1e-6

    # Replace with plain nn.Linear (`HERB_MERGE_MODALITY_LORA=1` 0.00ms overhead path)
    replaced = merge_modality_lora(omni.backbone, replace_with_linear=True)
    assert replaced == 4 * 7
    assert not any(isinstance(m, ModalityLoRALinear) for m in omni.backbone.modules())
    with torch.no_grad():
        plain_linear_out = omni.backbone(input_ids=input_ids)["last_hidden_state"]
    assert (plain_linear_out - gated_mm_out).abs().max().item() < 1e-5


def test_modality_lora_context_nesting_and_env_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_modality_lora_active() is False
    with modality_lora_context(active=True):
        assert is_modality_lora_active() is True
        with modality_lora_context(active=False):
            assert is_modality_lora_active() is False
        assert is_modality_lora_active() is True
    assert is_modality_lora_active() is False

    # Context resets cleanly even when an exception occurs inside the block
    with pytest.raises(RuntimeError):
        with modality_lora_context(active=True):
            assert is_modality_lora_active() is True
            raise RuntimeError("boom")
    assert is_modality_lora_active() is False

    # Env var HERB_MERGE_MODALITY_LORA=1 auto-merges at construction
    monkeypatch.setenv("HERB_MERGE_MODALITY_LORA", "1")
    omni, _ = _make_mini_omni(num_layers=2, hidden_size=32, lora_rank=4)
    assert all(m.is_merged for m in omni.lora_modules)


# ---------------------------------------------------------------------------
# 3. Inline `<asset>` Span Injection & Media Projector Tests
# ---------------------------------------------------------------------------


def test_find_asset_placeholder_spans_and_multi_image_inline_splicing() -> None:
    # Simulate TypeSafe Payload 2 text:
    # state: "Scene <shelf_liquids>"  |  instructions: "Where is <water_molecule>?"
    tokens = ["Scene", " ", "<", "shelf_liquids", ">", " Where", " is", " ", "<", "water_molecule", ">", "?"]
    text = "".join(tokens)
    offsets: list[tuple[int, int]] = []
    pos = 0
    for tok in tokens:
        offsets.append((pos, pos + len(tok)))
        pos += len(tok)

    placeholders = find_asset_placeholder_spans(
        text, offsets, known_keys={"shelf_liquids", "water_molecule", "unused_key"}
    )
    assert placeholders == [
        PlaceholderSpan(key="shelf_liquids", start=2, end=5),
        PlaceholderSpan(key="water_molecule", start=8, end=11),
    ]

    h_dim = 16
    text_embeds = torch.randn(len(tokens), h_dim, requires_grad=True)
    img_start = torch.full((1, h_dim), 10.0)
    img_end = torch.full((1, h_dim), -10.0)
    aud_start = torch.full((1, h_dim), 20.0)
    aud_end = torch.full((1, h_dim), -20.0)

    shelf_patches = torch.randn(12, h_dim, requires_grad=True)  # 3x4 grid
    water_patches = torch.randn(4, h_dim, requires_grad=True)  # 2x2 grid
    extra_audio = torch.randn(5, h_dim, requires_grad=True)  # unreferenced -> prefix fallback!

    shelf_span = wrap_media_span("shelf_liquids", "image", shelf_patches, img_start, img_end, hp=6, wp=8, hg=3, wg=4)
    water_span = wrap_media_span("water_molecule", "image", water_patches, img_start, img_end, hp=4, wp=4, hg=2, wg=2)
    aud_span = wrap_media_span("lab_narration", "audio", extra_audio, aud_start, aud_end)

    spliced = splice_inline_media_embeds(
        text_embeds,
        placeholder_spans=placeholders,
        media_spans=[shelf_span, water_span, aud_span],
        prefix_insert_pos=0,
    )

    # Expected length:
    # lab_narration fallback (5+2=7) + text[0:2] (2) + shelf (12+2=14)
    # + text[5:8] (3) + water (4+2=6) + text[11:12] (1) = 33
    assert spliced.inputs_embeds.shape == (33, h_dim)
    assert len(spliced.media_coords) == 3

    c_aud = spliced.coord_for("lab_narration")
    assert (c_aud.start, c_aud.end, c_aud.content_start, c_aud.content_end) == (0, 7, 1, 6)
    assert c_aud.was_inline is False

    c_shelf = spliced.coord_for("shelf_liquids")
    assert (c_shelf.start, c_shelf.end, c_shelf.content_start, c_shelf.content_end) == (9, 23, 10, 22)
    assert (c_shelf.hp, c_shelf.wp, c_shelf.hg, c_shelf.wg) == (6, 8, 3, 4)
    assert c_shelf.num_content_tokens == c_shelf.hg * c_shelf.wg == 12
    assert c_shelf.was_inline is True

    c_water = spliced.coord_for("water_molecule")
    assert (c_water.start, c_water.end, c_water.content_start, c_water.content_end) == (26, 32, 27, 31)
    assert (c_water.hp, c_water.wp, c_water.hg, c_water.wg) == (4, 4, 2, 2)
    assert c_water.num_content_tokens == 4
    assert c_water.was_inline is True

    # Boundary tokens and untouched text tokens match verbatim
    assert torch.allclose(spliced.inputs_embeds[c_shelf.start], img_start[0])
    assert torch.allclose(spliced.inputs_embeds[c_shelf.end - 1], img_end[0])
    assert torch.allclose(spliced.inputs_embeds[c_shelf.content_start : c_shelf.content_end], shelf_patches)
    assert torch.allclose(spliced.inputs_embeds[7:9], text_embeds[0:2])
    assert torch.allclose(spliced.inputs_embeds[23:26], text_embeds[5:8])
    assert torch.allclose(spliced.inputs_embeds[32:33], text_embeds[11:12])

    # Candle `inline_spans: Vec<(usize, Tensor)>` alignment
    assert [off for off, _ in spliced.inline_spans_candle] == [0, 9, 26]
    assert [t.shape[0] for _, t in spliced.inline_spans_candle] == [7, 14, 6]

    # Span remapping maps original " Where is " [5, 8) -> [23, 26) and "?" [11, 12) -> [32, 33)
    assert spliced.remap_span(5, 8) == (23, 26)
    assert spliced.remap_span(11, 12) == (32, 33)

    # Full autograd flow through text + every spliced media tensor
    spliced.inputs_embeds.sum().backward()
    assert text_embeds.grad is not None and text_embeds.grad[0].abs().sum() > 0
    assert text_embeds.grad[2:5].abs().sum() == 0  # replaced placeholder tokens received no grad
    assert shelf_patches.grad is not None and shelf_patches.grad.abs().sum() > 0
    assert water_patches.grad is not None and water_patches.grad.abs().sum() > 0
    assert extra_audio.grad is not None and extra_audio.grad.abs().sum() > 0


def test_splice_pure_prefix_fallback_after_bos() -> None:
    text_embeds = torch.randn(1, 6, 16)
    img = MediaSpan(key="img_0", modality="image", embeds=torch.randn(10, 16), hp=4, wp=4, hg=2, wg=4)
    spliced = splice_inline_media_embeds(text_embeds, placeholder_spans=[], media_spans=[img], prefix_insert_pos=1)
    assert spliced.inputs_embeds.shape == (1, 16, 16)
    coord = spliced.coord_for("img_0")
    assert (coord.start, coord.end, coord.content_start, coord.content_end) == (1, 11, 2, 10)
    assert coord.was_inline is False
    assert torch.allclose(spliced.inputs_embeds[0, 0], text_embeds[0, 0])  # BOS stayed at 0
    assert torch.allclose(spliced.inputs_embeds[0, 11:], text_embeds[0, 1:])


def test_projectors_pixel_shuffle_budget_and_dasheng_stride() -> None:
    proj = NaFlexPixelShuffleProjector(in_dim=32, hidden_dim=48, out_dim=64, scale=2)
    # 2 images: 16x16 (256 raw -> 64 shuffled) and 24x24 (576 raw -> 144 shuffled)
    patches = torch.randn(2, 576, 32)
    shapes = torch.tensor([[16, 16], [24, 24]], dtype=torch.long)

    # Default unbudgeted (16x16 -> 8x8=64, 24x24 -> 12x12=144)
    grids_144 = proj.forward_with_grids(patches, shapes, max_tokens=144)
    assert (grids_144[0].hg, grids_144[0].wg, grids_144[0].tokens.shape) == (8, 8, (64, 64))
    assert (grids_144[1].hg, grids_144[1].wg, grids_144[1].tokens.shape) == (12, 12, (144, 64))

    # Capped to 64 tokens/image (24x24 shrinks to 8x8=64) and 100 tokens/image (10x10=100)
    grids_64 = proj.forward_with_grids(patches, shapes, max_tokens=64)
    assert grids_64[1].hg * grids_64[1].wg <= 64
    grids_100 = proj.forward_with_grids(patches, shapes, max_tokens=100)
    assert grids_100[1].hg * grids_100[1].wg <= 100

    # Odd spatial shape (7x9) pads cleanly to (8x10 -> 4x5=20)
    odd_out = proj.forward_with_grids(torch.randn(1, 63, 32), torch.tensor([[7, 9]]))
    assert (odd_out[0].hp, odd_out[0].wp, odd_out[0].hg, odd_out[0].wg) == (7, 9, 4, 5)
    assert odd_out[0].tokens.shape == (20, 64)

    # Dasheng audio projector handles short and variable-length audio
    aud_proj = DashengAudioProjector(in_dim=32, hidden_dim=48, out_dim=64, pool_stride=4)
    enc = torch.randn(2, 18, 32)
    out_a, lens_a = aud_proj(enc, actual_mel_frames=[64, 20])
    assert out_a.shape == (2, 5, 64)
    assert lens_a == [4, 2]
    short_a, short_lens = aud_proj(torch.randn(1, 2, 32))
    assert short_a.shape == (1, 1, 64) and short_lens == [1]


# ---------------------------------------------------------------------------
# 4. Bridge-Free SpatialBoxHeadV3 & Multi-Image Cross-Ref Localization Tests
# ---------------------------------------------------------------------------


def test_spatial_box_head_v3_forward_invariants_and_gradients() -> None:
    torch.manual_seed(7)
    head = SpatialBoxHeadV3(vis_dim=48, text_dim=64, hidden_dim=32)

    # Verify zero MultiheadAttention blocks inside SpatialBoxHeadV3 (bridge-free UNet/FPN skip!)
    assert not any(isinstance(m, nn.MultiheadAttention) for m in head.modules())

    for seed, (hp, wp, hg, wg) in enumerate(((12, 16, 6, 8), (16, 16, 8, 8), (10, 14, 5, 7))):
        torch.manual_seed(100 + seed)
        ctx_vis = torch.randn(hg * wg, 64, requires_grad=True)
        vis_patches = torch.randn(hp * wp, 48, requires_grad=True)

        out = head(ctx_vis=ctx_vis, hg=hg, wg=wg, vis_patches=vis_patches, hp=hp, wp=wp)
        box = out["box"]
        assert box.shape == (4,)
        top, left, bottom, right = [float(v.item()) for v in box]
        assert 0.0 <= top <= bottom <= 1.0
        assert 0.0 <= left <= right <= 1.0

        conf = float(out["confidence"].item())
        assert 0.0 <= conf <= 1.0
        assert out["mask_logits"].shape == (hp, wp)
        assert out["mask_prob"].shape == (hp, wp)
        assert math.isclose(float(out["p_top"].sum().item()), 1.0, rel_tol=1e-4)
        assert math.isclose(float(out["p_bot"].sum().item()), 1.0, rel_tol=1e-4)
        assert math.isclose(float(out["p_left"].sum().item()), 1.0, rel_tol=1e-4)
        assert math.isclose(float(out["p_right"].sum().item()), 1.0, rel_tol=1e-4)

        # Differentiable IoU/GIoU + mask + confidence loss -> finite gradients everywhere
        target_box = torch.tensor([0.2, 0.25, 0.75, 0.8])
        iou, giou = box_iou_and_giou(box.unsqueeze(0), target_box.unsqueeze(0))
        loss = (
            (1.0 - giou.mean())
            + F.l1_loss(box, target_box)
            + F.binary_cross_entropy_with_logits(out["mask_logits"], torch.zeros_like(out["mask_logits"]))
            + F.binary_cross_entropy_with_logits(out["conf_logit"], iou.detach().squeeze(0))
        )
        head.zero_grad()
        loss.backward()

        assert ctx_vis.grad is not None and torch.isfinite(ctx_vis.grad).all() and ctx_vis.grad.abs().sum() > 0
        assert vis_patches.grad is not None and torch.isfinite(vis_patches.grad).all() and vis_patches.grad.abs().sum() > 0
        # Every parameter except unused optional `summary_proj` & `cross_ref_*` receives finite gradients
        for name, param in head.named_parameters():
            if name.startswith("summary_proj.") or name.startswith("cross_ref_"):
                continue
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_end_to_end_multi_image_cross_reference_box_localization() -> None:
    """Proves `<water_molecule>` inside `<shelf_liquids>` & `<jev_ph>` works with zero cross-image adapters."""
    omni, _ = _make_mini_omni(
        num_layers=3,
        hidden_size=64,
        vis_dim=48,
        lora_rank=8,
        box_head_dim=32,
        attention_windows=(None, None, None),
    )
    omni.eval()

    torch.manual_seed(99)
    shelf_raw = torch.randn(16, 48)  # 4x4 raw -> 2x2=4 projected
    water_raw = torch.randn(16, 48)  # 4x4 raw -> 2x2=4 projected
    ph_raw = torch.randn(16, 48)  # 4x4 raw -> 2x2=4 projected

    shelf_span, shelf_skip = omni.prepare_vision_span("shelf_liquids", shelf_raw, (4, 4))
    water_span, _ = omni.prepare_vision_span("water_molecule", water_raw, (4, 4))
    ph_span, ph_skip = omni.prepare_vision_span("jev_ph", ph_raw, (4, 4))

    input_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    placeholders = [
        PlaceholderSpan("shelf_liquids", 1, 2),
        PlaceholderSpan("water_molecule", 5, 6),
        PlaceholderSpan("jev_ph", 8, 9),
    ]
    raw_skips = {"shelf_liquids": shelf_skip, "jev_ph": ph_skip}

    with torch.no_grad():
        res_shelf = omni.forward_inline(
            input_ids=input_ids,
            placeholder_spans=placeholders,
            media_spans=[shelf_span, water_span, ph_span],
            raw_vision_skips=raw_skips,
            target_box_key="shelf_liquids",
        )
        res_ph = omni.forward_inline(
            input_ids=input_ids,
            placeholder_spans=placeholders,
            media_spans=[shelf_span, water_span, ph_span],
            raw_vision_skips=raw_skips,
            target_box_key="jev_ph",
        )

    assert res_shelf["box_output"] is not None
    assert res_ph["box_output"] is not None
    box_s = res_shelf["box_output"]["box"]
    box_p = res_ph["box_output"]["box"]
    assert 0.0 <= box_s[0] <= box_s[2] <= 1.0 and 0.0 <= box_s[1] <= box_s[3] <= 1.0
    assert 0.0 <= box_p[0] <= box_p[2] <= 1.0 and 0.0 <= box_p[1] <= box_p[3] <= 1.0

    # Mutating the exemplar `<water_molecule>` MUST change `<shelf_liquids>` contextualized box output
    # because all UltraBERT layers jointly attend across inline `<water_molecule> <-> <shelf_liquids>`!
    water_span_alt, _ = omni.prepare_vision_span("water_molecule", torch.randn(16, 48) * 5.0, (4, 4))
    with torch.no_grad():
        res_shelf_alt = omni.forward_inline(
            input_ids=input_ids,
            placeholder_spans=placeholders,
            media_spans=[shelf_span, water_span_alt, ph_span],
            raw_vision_skips=raw_skips,
            target_box_key="shelf_liquids",
        )
    assert (res_shelf_alt["box_output"]["mask_logits"] - res_shelf["box_output"]["mask_logits"]).abs().max().item() > 1e-4


# ---------------------------------------------------------------------------
# 5. Shared-State Block-Diagonal Multi-Question Packing (`6q`) Tests
# ---------------------------------------------------------------------------


def test_shared_state_block_diag_mask_structure_6q() -> None:
    prefix_len = 12
    q_lens = [5, 7, 4, 6, 3, 5]
    total_len = prefix_len + sum(q_lens)

    mask = build_shared_state_block_diag_mask(prefix_len, q_lens)
    assert mask.shape == (total_len, total_len)
    assert mask.dtype == torch.bool

    # Prefix attends bidirectionally to prefix, NEVER to any question token
    assert bool(mask[:prefix_len, :prefix_len].all())
    assert bool((~mask[:prefix_len, prefix_len:]).all())

    # Each question q_k attends to prefix + self, ZERO attention to sibling q_j (k != j)
    spans: list[tuple[int, int]] = []
    cur = prefix_len
    for ql in q_lens:
        spans.append((cur, cur + ql))
        cur += ql

    for k, (ks, ke) in enumerate(spans):
        assert bool(mask[ks:ke, :prefix_len].all())
        assert bool(mask[ks:ke, ks:ke].all())
        for j, (js, je) in enumerate(spans):
            if j != k:
                assert bool((~mask[ks:ke, js:je]).all()), f"Leakage detected between q_{k} and q_{j}"

    # Additive float mask matches boolean mask exactly
    add_mask = build_shared_state_block_diag_mask(prefix_len, q_lens, dtype=torch.float32, return_additive=True)
    assert add_mask.dtype == torch.float32
    assert bool((add_mask[mask] == 0.0).all())
    assert bool(torch.isneginf(add_mask[~mask]).all())

    # Shared logical position IDs reset to prefix_len for every question
    pos = build_shared_state_position_ids(prefix_len, q_lens)
    assert pos.tolist()[:prefix_len] == list(range(prefix_len))
    for ks, ke in spans:
        assert pos[ks:ke].tolist() == list(range(prefix_len, prefix_len + (ke - ks)))


def test_shared_state_block_diag_strict_sibling_isolation_and_1q_equivalence() -> None:
    """Proves packed `Kq` forward == `K` independent `1q` passes AND `0.000000` sibling drift."""
    torch.manual_seed(2026)
    backbone = _MiniUltrabertBackbone(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        attention_windows=(10, 10, None),  # 2 sliding-window layers + 1 global layer!
    )
    backbone.eval()

    prefix = torch.randn(1, 14, 48)
    qs = [torch.randn(1, 5, 48), torch.randn(1, 7, 48), torch.randn(1, 4, 48)]
    q_lens = [q.shape[1] for q in qs]
    prefix_len = prefix.shape[1]

    packed_embeds = torch.cat([prefix, *qs], dim=1)
    packed_mask = build_shared_state_block_diag_mask(prefix_len, q_lens)
    packed_pos = build_shared_state_position_ids(prefix_len, q_lens)

    with torch.no_grad():
        packed_h = backbone(
            inputs_embeds=packed_embeds,
            attention_mask=packed_mask,
            position_ids=packed_pos,
        )["last_hidden_state"]

    # 1. Exact equivalence with independent 1q passes `[prefix, q_k]` (with prefix-no-leak mask)
    cursor = prefix_len
    for k, q in enumerate(qs):
        ql = q.shape[1]
        single_embeds = torch.cat([prefix, q], dim=1)
        single_mask = build_shared_state_block_diag_mask(prefix_len, [ql])
        single_pos = build_shared_state_position_ids(prefix_len, [ql])
        with torch.no_grad():
            single_h = backbone(
                inputs_embeds=single_embeds,
                attention_mask=single_mask,
                position_ids=single_pos,
            )["last_hidden_state"]

        # Prefix hidden states match identically
        assert (packed_h[:, :prefix_len] - single_h[:, :prefix_len]).abs().max().item() < 1e-5
        # Question q_k hidden states match identically
        diff_q = (packed_h[:, cursor : cursor + ql] - single_h[:, prefix_len:]).abs().max().item()
        assert diff_q < 1e-5, f"Packed vs 1q drift on q_{k}: {diff_q}"
        cursor += ql

    # 2. Mutating sibling q_1 MUST cause exact 0.000000 change on prefix, q_0, and q_2!
    qs_mut = [qs[0], torch.randn_like(qs[1]) * 100.0, qs[2]]
    packed_mut_embeds = torch.cat([prefix, *qs_mut], dim=1)
    with torch.no_grad():
        packed_mut_h = backbone(
            inputs_embeds=packed_mut_embeds,
            attention_mask=packed_mask,
            position_ids=packed_pos,
        )["last_hidden_state"]

    q0_end = prefix_len + q_lens[0]
    q1_end = q0_end + q_lens[1]
    assert (packed_mut_h[:, :prefix_len] - packed_h[:, :prefix_len]).abs().max().item() == 0.0
    assert (packed_mut_h[:, prefix_len:q0_end] - packed_h[:, prefix_len:q0_end]).abs().max().item() == 0.0
    assert (packed_mut_h[:, q1_end:] - packed_h[:, q1_end:]).abs().max().item() == 0.0
    assert (packed_mut_h[:, q0_end:q1_end] - packed_h[:, q0_end:q1_end]).abs().max().item() > 1e-1

    # Also test standalone sliding-window helper directly
    win_mask = apply_sliding_window_to_mask(packed_mask, packed_pos, local_window=10)
    assert win_mask.dtype == torch.bool
    # Prefix token 0 cannot see prefix token 13 under window=10
    assert not bool(win_mask[0, 13])
    # Question q_0 token 0 (logical pos=14) CAN see prefix token 4 (|14-4| == 10), NOT token 3 (|14-3| == 11)
    assert bool(win_mask[prefix_len, 4])
    assert not bool(win_mask[prefix_len, 3])


def test_serving_path_routing_and_token_budget_table() -> None:
    assert select_serving_attention_path(512) == "dense_sdpa_packed"
    assert select_serving_attention_path(1024) == "dense_sdpa_packed"
    assert select_serving_attention_path(1025) == "media_cache_varlen"
    # Critical #175 serving/training guard: `type: "box"` MUST run full-bidirectional
    # (never prefix-isolated shared-state packed) so target-scene visual patches attend to the query!
    assert select_serving_attention_path(512, question_type="box") == "full_bidirectional_box"
    assert select_serving_attention_path(2048, question_type="BOX") == "full_bidirectional_box"
    assert select_serving_attention_path(512, question_type="choice") == "dense_sdpa_packed"
    assert select_serving_attention_path(1500, question_type="noul") == "media_cache_varlen"

    # 4-image 6q Payload 2 stays inside <= 1024 dense SDPA fast-path at 64, 100, and 144 tok/img!
    for tok_per_img in (64, 100, 144):
        budget = compute_omni_v3_token_budget(
            num_images=4,
            tokens_per_image=tok_per_img,
            state_tokens=120,
            q_lens=[38, 38, 37, 37, 38, 37],
        )
        assert budget["packed_total_len"] <= 1024
        assert budget["serving_path"] == "dense_sdpa_packed"
        assert budget["token_reduction_factor"] >= 3.0


# ---------------------------------------------------------------------------
# 6. Two-Stage Spark Pilot Freeze Schedule Audit
# ---------------------------------------------------------------------------


def test_configure_training_stages_for_spark_pilot() -> None:
    omni, _ = _make_mini_omni(num_layers=4, hidden_size=64, lora_rank=8)

    # Stage 1: zero backbone params trainable; projectors + boundary embeds + box_head trainable
    s1 = omni.configure_training_stage("stage1_projector")
    assert s1["trainable_params"] > 0
    for name, p in omni.backbone.named_parameters():
        assert p.requires_grad is False, f"Stage 1 must freeze backbone param {name}"
    assert all(p.requires_grad for p in omni.vision_projector.parameters())
    assert all(p.requires_grad for p in omni.audio_projector.parameters())
    assert all(p.requires_grad for p in omni.box_head.parameters())
    assert omni.img_start_embed.requires_grad and omni.aud_end_embed.requires_grad

    # Stage 2 Arm A (gated LoRA): base backbone weights frozen, ONLY lora_A/lora_B + projectors/box trainable
    s2a = omni.configure_training_stage("stage2_lora")
    assert s2a["trainable_params"] > s1["trainable_params"]
    for name, p in omni.backbone.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad is True, f"Stage 2 LoRA must train {name}"
        else:
            assert p.requires_grad is False, f"Stage 2 LoRA must freeze base weight {name}"

    # Stage 2 Arm B (full unfreeze): base backbone weights trainable, LoRA adapters frozen
    s2b = omni.configure_training_stage("stage2_full")
    assert s2b["trainable_params"] > s2a["trainable_params"]
    for name, p in omni.backbone.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad is False
        else:
            assert p.requires_grad is True


def test_standalone_modality_lora_linear_fp32_and_bf16_parity() -> None:
    torch.manual_seed(11)
    for dtype in (torch.float32, torch.bfloat16):
        base = nn.Linear(32, 48, bias=True).to(dtype=dtype)
        ref = copy.deepcopy(base)
        wrapped = ModalityLoRALinear(base, rank=8, alpha=16.0)
        with torch.no_grad():
            wrapped.lora_B.normal_(std=0.2)

        x = torch.randn(3, 7, 32, dtype=dtype)
        with torch.no_grad():
            y_ref = ref(x)
            with modality_lora_context(active=False):
                y_off = wrapped(x)
            assert (y_off - y_ref).abs().max().item() == 0.0

            with modality_lora_context(active=True):
                y_on = wrapped(x)
            merged_lin = wrapped.to_merged_linear()
            y_merged = merged_lin(x)
            tol = 1e-5 if dtype == torch.float32 else 5e-2
            assert (y_on - y_merged).abs().max().item() < tol


def test_spatial_box_head_v3_with_query_summary_and_duplicate_placeholder_splicing() -> None:
    # Duplicate `<water_molecule>` placeholder spliced twice cleanly without prefix duplication
    text_embeds = torch.randn(8, 16)
    wm = MediaSpan("water_molecule", "image", torch.randn(6, 16), hp=4, wp=4, hg=2, wg=2)
    spliced = splice_inline_media_embeds(
        text_embeds,
        placeholder_spans=[("water_molecule", 1, 2), ("water_molecule", 5, 6)],
        media_spans=[wm],
    )
    assert len(spliced.coords_for("water_molecule")) == 2
    assert all(c.was_inline for c in spliced.media_coords)
    assert spliced.inputs_embeds.shape == (8 - 2 + 12, 16)

    # SpatialBoxHeadV3 with explicit query_summary exercises `summary_proj` gradients
    head = SpatialBoxHeadV3(vis_dim=32, text_dim=48, hidden_dim=32)
    ctx_vis = torch.randn(16, 48, requires_grad=True)
    vis_patches = torch.randn(64, 32, requires_grad=True)
    q_sum = torch.randn(5, 48, requires_grad=True)
    out = head(ctx_vis=ctx_vis, hg=4, wg=4, vis_patches=vis_patches, hp=8, wp=8, query_summary=q_sum)
    loss = out["box"].sum() + out["conf_logit"] + out["mask_logits"].mean()
    loss.backward()
    assert q_sum.grad is not None and torch.isfinite(q_sum.grad).all() and q_sum.grad.abs().sum() > 0
    for name, param in head.named_parameters():
        if name.startswith("cross_ref_"):
            continue
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"


def test_spatial_box_head_v3_cross_ref_shortcut_parity_and_border_suppression() -> None:
    torch.manual_seed(274)
    head = SpatialBoxHeadV3(vis_dim=32, text_dim=48, hidden_dim=32)
    ctx_vis = torch.randn(16, 48)
    # Build an 8x8 scene with an embedded 2x2 exemplar signature at rows 5..7, cols 5..7
    bg = torch.randn(1, 32)
    fg = torch.randn(1, 32)
    fg = fg - (fg @ bg.T) / (bg.norm() ** 2 + 1e-6) * bg
    scene = bg.repeat(64, 1) + 0.05 * torch.randn(64, 32)
    scene_grid = scene.view(8, 8, 32)
    scene_grid[5:7, 5:7] = fg.view(1, 1, 32)
    vis_patches = scene_grid.reshape(64, 32).clone().requires_grad_(True)

    # 1. Exact 0.000000 single-image parity when ref_vis_patches=None
    out_single_a = head(ctx_vis=ctx_vis, hg=4, wg=4, vis_patches=vis_patches, hp=8, wp=8)
    out_single_b = head(ctx_vis=ctx_vis, hg=4, wg=4, vis_patches=vis_patches, hp=8, wp=8, ref_vis_patches=None)
    assert (out_single_a["box"] - out_single_b["box"]).abs().max().item() == 0.0
    assert (out_single_a["mask_logits"] - out_single_b["mask_logits"]).abs().max().item() == 0.0
    assert (out_single_a["conf_logit"] - out_single_b["conf_logit"]).abs().max().item() == 0.0

    # 2. Border-suppressed 4x4 exemplar (border = bg, interior = fg) activates mask peak at [5:7, 5:7]
    ref_grid = bg.repeat(16, 1).view(4, 4, 32)
    ref_grid[1:3, 1:3] = fg.view(1, 1, 32)
    ref_patches = ref_grid.reshape(16, 32)
    out_ref = head(
        ctx_vis=ctx_vis,
        hg=4,
        wg=4,
        vis_patches=vis_patches,
        hp=8,
        wp=8,
        ref_vis_patches=[ref_patches],
        ref_grids=[(4, 4)],
    )
    delta_mask = out_ref["mask_logits"] - out_single_a["mask_logits"]
    assert delta_mask[5:7, 5:7].mean().item() > delta_mask[0:4, 0:4].mean().item() + 0.5

    # 3. Full gradient flow into all cross_ref_* shortcut params
    head.zero_grad()
    loss = out_ref["box"].sum() + out_ref["conf_logit"] + out_ref["mask_logits"].mean()
    loss.backward()
    for name, param in head.named_parameters():
        if name.startswith("summary_proj."):
            continue
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/NaN grad on {name}"


def test_spatial_box_head_v3_escapes_center_collapse_and_converges_present_absent() -> None:
    from testforge.modeling.herb_omni_v3 import box_iou_and_giou, compute_spatial_box_v3_loss

    torch.manual_seed(345)
    head = SpatialBoxHeadV3(vis_dim=64, text_dim=64, hidden_dim=32)
    hp, wp, hg, wg = 16, 16, 8, 8
    bg = torch.randn(1, 64)
    fg = torch.randn(1, 64)
    fg = fg - (fg @ bg.T) / (bg.norm() ** 2 + 1e-6) * bg
    scene = (bg.repeat(hp * wp, 1) + 0.05 * torch.randn(hp * wp, 64)).view(hp, wp, 64)
    scene[11:15, 11:15] = fg.view(1, 1, 64) + 0.02 * torch.randn(4, 4, 64)
    ref = bg.repeat(36, 1).view(6, 6, 64)
    ref[1:5, 1:5] = fg.view(1, 1, 64)
    neg_ref = bg.repeat(36, 1) + 0.05 * torch.randn(36, 64)
    ctx = torch.randn(hg * wg, 64) * 0.1
    gt = torch.tensor([11 / 16, 11 / 16, 15 / 16, 15 / 16], dtype=torch.float32)

    # 1. Step-0 zero-shot box escapes center collapse [0.5, 0.5] toward bottom-right corner!
    head.eval()
    with torch.no_grad():
        out0 = head.forward_single(
            ctx, hg, wg, scene.reshape(hp * wp, 64), hp, wp, ref_vis_patches=[ref.reshape(36, 64)], ref_grids=[(6, 6)]
        )
    cy0 = 0.5 * (float(out0["box"][0]) + float(out0["box"][2]))
    cx0 = 0.5 * (float(out0["box"][1]) + float(out0["box"][3]))
    assert cy0 > 0.65 and cx0 > 0.65, f"Center-collapsed at step 0: box={out0['box'].tolist()}"

    # 2. Fast 45-step convergence on BOTH present IoU AND absent confidence separation!
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3)
    for _ in range(45):
        opt.zero_grad()
        op = head.forward_single(
            ctx, hg, wg, scene.reshape(hp * wp, 64), hp, wp, ref_vis_patches=[ref.reshape(36, 64)], ref_grids=[(6, 6)]
        )
        oa = head.forward_single(
            ctx, hg, wg, scene.reshape(hp * wp, 64), hp, wp, ref_vis_patches=[neg_ref], ref_grids=[(6, 6)]
        )
        loss = (
            compute_spatial_box_v3_loss(op, gt, present=True)["loss"]
            + compute_spatial_box_v3_loss(oa, None, present=False)["loss"]
        )
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        op = head.forward_single(
            ctx, hg, wg, scene.reshape(hp * wp, 64), hp, wp, ref_vis_patches=[ref.reshape(36, 64)], ref_grids=[(6, 6)]
        )
        oa = head.forward_single(
            ctx, hg, wg, scene.reshape(hp * wp, 64), hp, wp, ref_vis_patches=[neg_ref], ref_grids=[(6, 6)]
        )
        iou1, _ = box_iou_and_giou(op["box"], gt)
    assert float(iou1.item()) >= 0.75, f"Low IoU after 45 steps: {iou1.item():.4f}"
    assert float(op["confidence"].item()) >= 0.80
    assert float(oa["confidence"].item()) <= 0.20


def test_vision_projector_preserves_inter_image_contrast_under_shared_dc() -> None:
    torch.manual_seed(352)
    proj = NaFlexPixelShuffleProjector(in_dim=64, hidden_dim=64, out_dim=64, scale=2)
    # Simulate SigLIP2 patches with strong shared DC mean (~0.85 cosine between red & blue)
    dc = torch.randn(1, 1, 64) * 1.5
    color_dir = torch.randn(1, 1, 64) * 0.8
    red_p = dc + color_dir + torch.randn(1, 64, 64) * 0.3
    blue_p = dc - color_dir + torch.randn(1, 64, 64) * 0.3
    shapes = torch.tensor([[8, 8]], dtype=torch.long)
    out_r = proj(red_p, shapes)[0]
    out_b = proj(blue_p, shapes)[0]
    diff = (out_r - out_b).abs().mean().item()
    assert diff >= 0.03, f"Vision projector collapsed inter-image contrast: diff={diff:.5f}"
    assert float(proj.out_scale.item()) == pytest.approx(0.06, abs=1e-6)

