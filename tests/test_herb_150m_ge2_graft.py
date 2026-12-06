"""First-class invariant & zero-torch contract tests for ``Herb-150M + EG2`` Single-Checkpoint Graft (``HER-69``)."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_herb_150m_ge2_graft as graft_cli  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on zero-torch hub CI
    _HAS_TORCH = False

if _HAS_TORCH:
    from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
    from testforge.modeling.heads import HybridSetAttentionHead
    from testforge.modeling.herb_150m_ge2_graft import (
        Herb150mGe2Graft,
        Herb150mGe2GraftConfig,
        ModalityLoRAConfig,
        compute_spatial_box_v3_loss,
        graft_weights_from_150m_and_eg2,
    )
    from testforge.training.losses import audit_zero_wd_names


# ---------------------------------------------------------------------------
# Lightweight Synthetic UltraBERT-150M + EG2 Vision/Audio Test Doubles
# ---------------------------------------------------------------------------

if _HAS_TORCH:

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    class _MiniRotary(nn.Module):
        def __init__(self, theta: float, head_dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.to(x.device).view(1, 1, -1)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)

    class _MiniUltrabertConfig:
        def __init__(
            self,
            *,
            vocab_size: int = 256,
            hidden_size: int = 32,
            intermediate_size: int = 64,
            num_hidden_layers: int = 4,
            num_attention_heads: int = 4,
        ) -> None:
            self.model_type = "ultrabert"
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.num_hidden_layers = num_hidden_layers
            self.num_attention_heads = num_attention_heads
            self.num_key_value_heads = num_attention_heads
            self.head_dim = hidden_size // num_attention_heads
            self.attention_windows = [16, 16, None, 16][:num_hidden_layers]
            self.rope_theta = [10000.0, 10000.0, 2560000.0, 10000.0][:num_hidden_layers]

        def to_dict(self) -> dict[str, Any]:
            return {
                "model_type": self.model_type,
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "attention_windows": list(self.attention_windows),
                "rope_theta": list(self.rope_theta),
            }

    class _MiniSelfAttn(nn.Module):
        def __init__(self, hidden: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.hd = hidden // heads
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            b, l, _ = x.shape
            q = self.q_proj(x).view(b, l, self.heads, self.hd).transpose(1, 2)
            k = self.k_proj(x).view(b, l, self.heads, self.hd).transpose(1, 2)
            v = self.v_proj(x).view(b, l, self.heads, self.hd).transpose(1, 2)
            cos, sin = position_embeddings
            cos_u = cos.unsqueeze(1)
            sin_u = sin.unsqueeze(1)
            q = (q * cos_u) + (_rotate_half(q) * sin_u)
            k = (k * cos_u) + (_rotate_half(k) * sin_u)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
            return self.o_proj(out.transpose(1, 2).contiguous().view(b, l, self.heads * self.hd))

    class _MiniMLP(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MiniUltrabertLayer(nn.Module):
        def __init__(self, cfg: _MiniUltrabertConfig) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.self_attn = _MiniSelfAttn(cfg.hidden_size, cfg.num_attention_heads)
            self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.mlp = _MiniMLP(cfg.hidden_size, cfg.intermediate_size)

        def forward(
            self,
            x: torch.Tensor,
            *,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            sliding_window: int | None = None,
        ) -> torch.Tensor:
            del position_ids, sliding_window
            h = x + self.self_attn(self.input_layernorm(x), attention_mask, position_embeddings)
            return h + self.mlp(self.post_attention_layernorm(h))

    class _MiniUltrabertModel(nn.Module):
        def __init__(self, cfg: _MiniUltrabertConfig) -> None:
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList([_MiniUltrabertLayer(cfg) for _ in range(cfg.num_hidden_layers)])
            self.norm = nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.rotary_emb = nn.ModuleDict(
                {str(base).replace(".", "_"): _MiniRotary(base, cfg.head_dim) for base in set(cfg.rope_theta)}
            )

    class _MiniVisionEncoder(nn.Module):
        """Pre-pool 768-d style patch encoder (tiny dim=24 in unit tests)."""

        def __init__(self, vis_dim: int = 24, in_dim: int = 12) -> None:
            super().__init__()
            self.proj = nn.Linear(in_dim, vis_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.gelu(self.proj(x))

    class _MiniGemma4Vision(nn.Module):
        """Mimics Gemma4VisionModel: ``encoder`` -> pre-pool patches, then kxk average pooler."""

        def __init__(self, vis_dim: int = 24, in_dim: int = 12, pooling_k: int = 3) -> None:
            super().__init__()
            self.pooling_k = pooling_k
            self.calls = 0
            self.config = type(
                "VisCfg",
                (),
                {
                    "model_type": "gemma4_vision",
                    "hidden_size": vis_dim,
                    "pooling_kernel_size": pooling_k,
                    "default_output_length": 4,
                    "to_dict": lambda self_: {
                        "model_type": "gemma4_vision",
                        "hidden_size": vis_dim,
                        "pooling_kernel_size": pooling_k,
                        "default_output_length": 4,
                    },
                },
            )()
            self.encoder = _MiniVisionEncoder(vis_dim=vis_dim, in_dim=in_dim)

        def forward(self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor) -> Any:
            self.calls += 1
            pre = self.encoder(pixel_values)  # [B_img, P, vis_dim]
            k = self.pooling_k
            pooled_chunks: list[torch.Tensor] = []
            for bi in range(pre.shape[0]):
                valid = (pixel_position_ids[bi] != -1).all(dim=-1)
                vp = pixel_position_ids[bi][valid]
                wp = int(vp[:, 0].max().item()) + 1
                hp = int(vp[:, 1].max().item()) + 1
                hg, wg = max(1, hp // k), max(1, wp // k)
                g = pre[bi, : hp * wp].view(hp, wp, -1)
                p2 = g[: hg * k, : wg * k].view(hg, k, wg, k, -1).mean(dim=(1, 3)).reshape(hg * wg, -1)
                pooled_chunks.append(p2)
            out_hs = torch.cat(pooled_chunks, dim=0)
            return type("VisOut", (), {"last_hidden_state": out_hs})()

    class _MiniGemma4Audio(nn.Module):
        """Mimics Gemma4AudioModel: outputs ``last_hidden_state`` [B, T, 48] + bool ``attention_mask``."""

        def __init__(self, in_dim: int = 16, hidden_dim: int = 32, output_proj_dims: int = 48) -> None:
            super().__init__()
            self.calls = 0
            self.config = type(
                "AudCfg",
                (),
                {
                    "model_type": "gemma4_audio",
                    "hidden_size": hidden_dim,
                    "output_proj_dims": output_proj_dims,
                    "to_dict": lambda self_: {
                        "model_type": "gemma4_audio",
                        "hidden_size": hidden_dim,
                        "output_proj_dims": output_proj_dims,
                    },
                },
            )()
            self.conformer = nn.Linear(in_dim, hidden_dim)
            self.output_proj = nn.Linear(hidden_dim, output_proj_dims)

        def forward(self, input_features: torch.Tensor, input_features_mask: torch.Tensor | None = None) -> Any:
            self.calls += 1
            hs = self.output_proj(F.silu(self.conformer(input_features)))
            mask = input_features_mask if input_features_mask is not None else torch.ones(hs.shape[:2], dtype=torch.bool, device=hs.device)
            return type("AudOut", (), {"last_hidden_state": hs, "attention_mask": mask})()

    def _build_tiny_graft(seed: int = 17, *, rank: int = 4) -> tuple[Herb150mGe2Graft, _MiniUltrabertModel, HybridSetAttentionHead]:
        torch.manual_seed(seed)
        t_cfg = _MiniUltrabertConfig(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4)
        bb = _MiniUltrabertModel(t_cfg)
        ref_bb = copy.deepcopy(bb)

        head = HybridSetAttentionHead(
            hidden_size=32,
            num_layers=4,
            width=16,
            sab_heads=2,
            sab_ffn=32,
            scalar_mix_stride=2,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
        ).float()
        ref_head = copy.deepcopy(head)

        vis = _MiniGemma4Vision(vis_dim=24, in_dim=12, pooling_k=3)
        aud = _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=48)
        g_cfg = Herb150mGe2GraftConfig.from_component_configs(
            t_cfg,
            vis.config,
            aud.config,
            {
                "head_width": 16,
                "sab_heads": 2,
                "sab_ffn": 32,
                "scalar_mix_stride": 2,
                "use_scalar_mix": True,
                "per_type_scalar_mix": True,
                "cal_a": [0.2, -0.1, 0.3],
                "cal_b": [-0.04, 0.25, 0.0],
            },
            box_head_dim=16,
            modality_lora=ModalityLoRAConfig(rank=rank, alpha=float(rank)),
        )
        graft = Herb150mGe2Graft(
            g_cfg,
            backbone=bb,
            gemma4_vision=vis,
            gemma4_audio=aud,
            decision_head=head,
            attach_lora=True,
        )
        # Set non-zero LoRA A AND non-zero LoRA B to prove active=False is strictly bypassed!
        with torch.no_grad():
            for lm in graft.lora_modules:
                lm.lora_A.normal_(std=0.25)
                lm.lora_B.normal_(std=0.25)
        return graft, ref_bb, ref_head

    def _make_grid_pos(hp: int = 6, wp: int = 6) -> torch.Tensor:
        coords = [[x, y] for y in range(hp) for x in range(wp)]
        return torch.tensor(coords, dtype=torch.long)


# ---------------------------------------------------------------------------
# PyTorch Architecture & Invariant Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_pure_text_bit_invariance_and_zero_media_calls() -> None:
    graft, ref_bb, ref_head = _build_tiny_graft(seed=101)
    graft.eval()
    ref_bb.eval()
    ref_head.eval()

    # Build unwrapped Herb-150M reference sharing identical backbone + head weights
    ref_cfg = copy.deepcopy(graft.config)
    ref_cfg.has_vision = False
    ref_cfg.has_audio = False
    ref_cfg.has_box_head = False
    ref_cfg.modality_lora = ModalityLoRAConfig(rank=0, alpha=0.0)
    ref_model = Herb150mGe2Graft(ref_cfg, backbone=ref_bb, decision_head=ref_head, attach_lora=False)
    ref_model.eval()

    input_ids = torch.randint(1, 250, (2, 18), dtype=torch.long)
    attn_mask = torch.ones((2, 18), dtype=torch.long)
    attn_mask[1, 15:] = 0
    q_spans = [(2, 6), (1, 5)]
    o_spans = [[(7, 10), (11, 14), (14, 17)], [(6, 9), (10, 14)]]
    q_types = torch.tensor([TYPE_CHOICE, TYPE_NOUL], dtype=torch.long)

    with torch.no_grad():
        out_graft = graft.forward_decisions(
            input_ids=input_ids,
            attention_mask=attn_mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=q_types,
        )
        out_ref = ref_model.forward_decisions(
            input_ids=input_ids,
            attention_mask=attn_mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=q_types,
        )

    assert out_graft["has_media"] is False
    assert graft.gemma4_vision.calls == 0
    assert graft.gemma4_audio.calls == 0
    max_diff = float((out_graft["logits"] - out_ref["logits"]).abs().max().item())
    assert max_diff == 0.0, f"Pure-text diff vs unwrapped Herb-150M was {max_diff} != 0.0"

    # Also prove calibrated text logits match 0.000000 max abs diff
    with torch.no_grad():
        cal_g = graft.forward_decisions(
            input_ids=input_ids,
            attention_mask=attn_mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=q_types,
            apply_calibration=True,
        )["logits"]
        cal_r = ref_model.forward_decisions(
            input_ids=input_ids,
            attention_mask=attn_mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=q_types,
            apply_calibration=True,
        )["logits"]
    assert float((cal_g - cal_r).abs().max().item()) == 0.0


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_zero_gradient_on_frozen_herb150m_across_stage1_and_stage2() -> None:
    graft, _, _ = _build_tiny_graft(seed=202)

    input_ids = torch.randint(1, 250, (1, 16), dtype=torch.long)
    pos_grid = _make_grid_pos(6, 6)
    pv_1 = torch.randn(1, 36, 12)
    pv_2 = torch.randn(2, 36, 12)
    pos_2 = torch.stack([pos_grid, pos_grid], dim=0)
    aud_feat = torch.randn(1, 10, 16)
    aud_mask = torch.ones((1, 10), dtype=torch.bool)
    aud_mask[0, 8:] = False

    def _assert_base_frozen(stage_name: str, expect_lora_grads: bool) -> None:
        graft.configure_training_stage(stage_name)  # type: ignore[arg-type]
        assert audit_zero_wd_names(graft.build_optimizer_param_groups()) == []
        base_snapshot = {
            n: p.detach().clone()
            for n, p in graft.named_parameters()
            if n.startswith("head.") or (n.startswith("backbone.") and not n.endswith((".lora_A", ".lora_B")))
        }
        optim = torch.optim.AdamW(graft.build_optimizer_param_groups(lr_proj=1e-2, lr_box=1e-2, lr_lora=1e-2))
        optim.zero_grad(set_to_none=True)

        # Single-image VQA + Multi-image VQA + Audio + Joint Omni + Spatial Box
        l_v1 = graft.forward_decisions(
            input_ids=input_ids,
            question_spans=[(1, 5)],
            option_spans=[[(6, 9), (10, 14)]],
            q_types=torch.tensor([TYPE_NOUL]),
            pixel_values=pv_1,
            image_position_ids=pos_grid.unsqueeze(0),
        )["logits"].sum()
        l_v2 = graft.forward_decisions(
            input_ids=input_ids,
            question_spans=[(1, 5)],
            option_spans=[[(6, 9), (10, 14)]],
            q_types=torch.tensor([TYPE_CHOICE]),
            pixel_values=pv_2,
            image_position_ids=pos_2,
        )["logits"].sum()
        l_aud = graft.forward_decisions(
            input_ids=input_ids,
            question_spans=[(1, 5)],
            option_spans=[[(6, 9), (10, 14)]],
            q_types=torch.tensor([TYPE_SCORE]),
            input_features=aud_feat,
            input_features_mask=aud_mask,
        )["logits"].sum()
        l_omni = graft.forward_decisions(
            input_ids=input_ids,
            question_spans=[(1, 5)],
            option_spans=[[(6, 9), (10, 14)]],
            q_types=torch.tensor([TYPE_CHOICE]),
            pixel_values=pv_1,
            image_position_ids=pos_grid.unsqueeze(0),
            input_features=aud_feat,
            input_features_mask=aud_mask,
        )["logits"].sum()
        box_out = graft.forward_box(
            input_ids=input_ids,
            pixel_values=pv_2,
            image_position_ids=pos_2,
            media_keys=["scene", "exemplar"],
            target_box_key="scene",
            question_span=(1, 5),
        )
        l_box = compute_spatial_box_v3_loss(box_out, [0.1, 0.2, 0.7, 0.8], present=True)["loss"]

        (l_v1 + l_v2 + l_aud + l_omni + l_box).backward()

        # Every frozen Herb-150M base parameter & decision head MUST have grad is None!
        for n, p in graft.named_parameters():
            if n in base_snapshot:
                assert p.grad is None, f"Frozen parameter {n} received unexpected gradient in {stage_name}"

        assert graft.vision_proj is not None and any(p.grad is not None and p.grad.abs().sum() > 0 for p in graft.vision_proj.parameters())
        assert graft.audio_proj is not None and any(p.grad is not None and p.grad.abs().sum() > 0 for p in graft.audio_proj.parameters())
        assert graft.box_head is not None and any(p.grad is not None and p.grad.abs().sum() > 0 for p in graft.box_head.parameters())

        lora_grads = [p.grad for n, p in graft.backbone.named_parameters() if n.endswith((".lora_A", ".lora_B"))]
        if expect_lora_grads:
            assert any(g is not None and g.abs().sum() > 0 for g in lora_grads)
        else:
            assert all(g is None for g in lora_grads)

        optim.step()
        for n, prev in base_snapshot.items():
            cur = dict(graft.named_parameters())[n]
            assert torch.equal(cur.detach(), prev), f"Frozen Herb-150M weight {n} mutated after step in {stage_name}!"

    _assert_base_frozen("stage1_projector", expect_lora_grads=False)
    _assert_base_frozen("stage2_modality_lora", expect_lora_grads=True)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_single_checkpoint_save_and_reload_exact_parity(tmp_path: Path) -> None:
    graft, _, _ = _build_tiny_graft(seed=303)
    graft.eval()

    ckpt_dir = tmp_path / "unified_graft"
    graft.save_pretrained(ckpt_dir)

    assert (ckpt_dir / "config.json").is_file()
    assert (ckpt_dir / "model.safetensors").is_file()
    assert not (ckpt_dir / "joint_head.safetensors").exists()

    # Verify all 7 Rust config.rs required prefix groups exist in flat model.safetensors
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
    for required_prefix in ("backbone.", "gemma4_vision.", "gemma4_audio.", "vision_proj.", "audio_proj.", "box_head.", "modality_cal.", "head."):
        assert any(k.startswith(required_prefix) for k in keys), f"Missing {required_prefix} in unified model.safetensors"

    def _bb_factory(cfg: Herb150mGe2GraftConfig) -> nn.Module:
        return _MiniUltrabertModel(
            _MiniUltrabertConfig(
                vocab_size=cfg.vocab_size,
                hidden_size=cfg.text_hidden_size,
                intermediate_size=cfg.intermediate_size,
                num_hidden_layers=cfg.num_hidden_layers,
                num_attention_heads=cfg.num_attention_heads,
            )
        )

    reloaded = Herb150mGe2Graft.from_pretrained(
        ckpt_dir,
        backbone_factory=_bb_factory,
        vision_factory=lambda cfg: _MiniGemma4Vision(vis_dim=cfg.vision_hidden_size, in_dim=12, pooling_k=3),
        audio_factory=lambda cfg: _MiniGemma4Audio(in_dim=16, hidden_dim=cfg.audio_hidden_size, output_proj_dims=cfg.audio_output_dim),
    )
    reloaded.eval()

    input_ids = torch.randint(1, 250, (1, 16), dtype=torch.long)
    pos_grid = _make_grid_pos(6, 6).unsqueeze(0)
    pv = torch.randn(1, 36, 12)
    aud_feat = torch.randn(1, 8, 16)
    aud_mask = torch.ones((1, 8), dtype=torch.bool)
    q_s = [(1, 5)]
    o_s = [[(6, 9), (10, 14)]]
    qt = torch.tensor([TYPE_CHOICE])

    with torch.no_grad():
        # Pure-text parity
        t1 = graft.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt)["logits"]
        t2 = reloaded.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt)["logits"]
        assert float((t1 - t2).abs().max().item()) == 0.0

        # Vision parity
        v1 = graft.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt, pixel_values=pv, image_position_ids=pos_grid)["logits"]
        v2 = reloaded.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt, pixel_values=pv, image_position_ids=pos_grid)["logits"]
        assert float((v1 - v2).abs().max().item()) == 0.0

        # Audio parity
        a1 = graft.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt, input_features=aud_feat, input_features_mask=aud_mask)["logits"]
        a2 = reloaded.forward_decisions(input_ids=input_ids, question_spans=q_s, option_spans=o_s, q_types=qt, input_features=aud_feat, input_features_mask=aud_mask)["logits"]
        assert float((a1 - a2).abs().max().item()) == 0.0

        # Box parity
        b1 = graft.forward_box(input_ids=input_ids, pixel_values=pv, image_position_ids=pos_grid, target_box_key="img_0", question_span=(1, 5))["box"]
        b2 = reloaded.forward_box(input_ids=input_ids, pixel_values=pv, image_position_ids=pos_grid, target_box_key="img_0", question_span=(1, 5))["box"]
        assert float((b1 - b2).abs().max().item()) == 0.0


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_shared_state_block_diagonal_add_and_reorder_invariance() -> None:
    graft, _, _ = _build_tiny_graft(seed=404)
    graft.eval()

    prefix_ids = torch.randint(1, 250, (1, 10), dtype=torch.long)
    q0 = torch.randint(1, 250, (1, 12), dtype=torch.long)
    q1 = torch.randint(1, 250, (1, 14), dtype=torch.long)
    q2 = torch.randint(1, 250, (1, 11), dtype=torch.long)

    q_meta = [
        (q0, (0, 4), [(4, 8), (8, 12)], TYPE_NOUL),
        (q1, (1, 5), [(5, 9), (9, 12), (12, 14)], TYPE_CHOICE),
        (q2, (0, 3), [(3, 6), (6, 9), (9, 11)], TYPE_SCORE),
    ]
    pv = torch.randn(1, 36, 12)
    pos_grid = _make_grid_pos(6, 6).unsqueeze(0)
    aud_feat = torch.randn(1, 6, 16)
    aud_mask = torch.ones((1, 6), dtype=torch.bool)

    for use_media in (False, True):
        media_kw = (
            {"pixel_values": pv, "image_position_ids": pos_grid, "input_features": aud_feat, "input_features_mask": aud_mask}
            if use_media
            else {}
        )
        with torch.no_grad():
            # 1q independent baselines
            indep_logits = []
            for q_ids, qs, os_, qt in q_meta:
                out_1 = graft.forward_shared_state_decisions(
                    prefix_input_ids=prefix_ids,
                    q_input_ids_list=[q_ids],
                    question_spans=[qs],
                    option_spans=[os_],
                    q_types=torch.tensor([qt]),
                    **media_kw,
                )
                indep_logits.append(out_1["logits"][0, : len(os_)])

            # Add invariance: packed 2q vs 3q
            out_2q = graft.forward_shared_state_decisions(
                prefix_input_ids=prefix_ids,
                q_input_ids_list=[q_meta[0][0], q_meta[1][0]],
                question_spans=[q_meta[0][1], q_meta[1][1]],
                option_spans=[q_meta[0][2], q_meta[1][2]],
                q_types=torch.tensor([q_meta[0][3], q_meta[1][3]]),
                **media_kw,
            )
            out_3q = graft.forward_shared_state_decisions(
                prefix_input_ids=prefix_ids,
                q_input_ids_list=[m[0] for m in q_meta],
                question_spans=[m[1] for m in q_meta],
                option_spans=[m[2] for m in q_meta],
                q_types=torch.tensor([m[3] for m in q_meta]),
                **media_kw,
            )
            # Reorder invariance: [q2, q0, q1]
            perm = [2, 0, 1]
            out_reord = graft.forward_shared_state_decisions(
                prefix_input_ids=prefix_ids,
                q_input_ids_list=[q_meta[i][0] for i in perm],
                question_spans=[q_meta[i][1] for i in perm],
                option_spans=[q_meta[i][2] for i in perm],
                q_types=torch.tensor([q_meta[i][3] for i in perm]),
                **media_kw,
            )

        for qi in range(2):
            k_i = len(q_meta[qi][2])
            assert float((out_2q["logits"][qi, :k_i] - indep_logits[qi]).abs().max().item()) < 1e-5
        for qi in range(3):
            k_i = len(q_meta[qi][2])
            assert float((out_3q["logits"][qi, :k_i] - indep_logits[qi]).abs().max().item()) < 1e-5
        for new_idx, orig_idx in enumerate(perm):
            k_i = len(q_meta[orig_idx][2])
            assert float((out_reord["logits"][new_idx, :k_i] - indep_logits[orig_idx]).abs().max().item()) < 1e-5


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_graft_weights_from_herb150m_and_eg2_bundles(tmp_path: Path) -> None:
    donor, _, _ = _build_tiny_graft(seed=505)
    target, _, _ = _build_tiny_graft(seed=606)

    h_dir = tmp_path / "herb150m"
    h_dir.mkdir()
    bb_sd = {k: v.detach().cpu() for k, v in donor.backbone.state_dict().items() if not k.endswith((".lora_A", ".lora_B"))}
    save_file(bb_sd, str(h_dir / "model.safetensors"))
    save_file({k: v.detach().cpu() for k, v in donor.head.state_dict().items()}, str(h_dir / "joint_head.safetensors"))
    (h_dir / "decision_config.json").write_text(json.dumps({"cal_a": [0.27, -0.14, 0.34], "cal_b": [-0.04, 0.31, 0.0]}))

    eg2_dir = tmp_path / "eg2" / "backbone"
    eg2_dir.mkdir(parents=True)
    eg2_sd = {}
    for k, v in donor.gemma4_vision.state_dict().items():
        eg2_sd[f"vision_tower.{k}"] = v.detach().cpu()
    for k, v in donor.gemma4_audio.state_dict().items():
        eg2_sd[f"audio_tower.{k}"] = v.detach().cpu()
    save_file(eg2_sd, str(eg2_dir / "model.safetensors"))

    stats = graft_weights_from_150m_and_eg2(target, herb150m_dir=h_dir, eg2_dir=tmp_path / "eg2")
    assert stats["backbone_tensors_loaded"] == len(bb_sd)
    assert stats["vision_tensors_loaded"] > 0
    assert stats["audio_tensors_loaded"] > 0
    assert target.config.cal_a == [0.27, -0.14, 0.34]
    for k, dv in bb_sd.items():
        assert torch.equal(target.backbone.state_dict()[k], dv)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_cobatched_pure_text_and_multimodal_save_reload_bit_invariance(tmp_path: Path) -> None:
    """Prove pure-text readout + ScalarMix + cal_a/b stay 0.000000 invariant even when co-batched after Stage 1+2."""
    graft, ref_bb, ref_head = _build_tiny_graft(seed=707)
    ref_cfg = copy.deepcopy(graft.config)
    ref_cfg.has_vision = False
    ref_cfg.has_audio = False
    ref_cfg.has_box_head = False
    ref_cfg.modality_lora = ModalityLoRAConfig(rank=0, alpha=0.0)
    ref_model = Herb150mGe2Graft(ref_cfg, backbone=ref_bb, decision_head=ref_head, attach_lora=False)
    ref_model.eval()

    pos_grid = _make_grid_pos(6, 6).unsqueeze(0)
    pv = torch.randn(1, 36, 12)
    aud_feat = torch.randn(1, 8, 16)
    aud_mask = torch.ones((1, 8), dtype=torch.bool)
    train_ids = torch.randint(1, 250, (1, 14), dtype=torch.long)

    # Train BOTH Stage 1 (projectors + box_head) AND Stage 2 (ModalityLoRALinear + projectors)
    for stage_name in ("stage1_projector", "stage2_modality_lora"):
        graft.configure_training_stage(stage_name)  # type: ignore[arg-type]
        assert not any(p.requires_grad for p in graft.head.parameters())
        assert not graft.modality_cal.cal_a.requires_grad
        assert not graft.modality_cal.cal_b.requires_grad
        opt = torch.optim.AdamW(graft.build_optimizer_param_groups(lr_proj=5e-3, lr_box=5e-3, lr_lora=5e-3))
        opt.zero_grad(set_to_none=True)
        out_m = graft.forward_decisions(
            input_ids=train_ids,
            question_spans=[(1, 5)],
            option_spans=[[(6, 9), (10, 13)]],
            q_types=torch.tensor([TYPE_CHOICE]),
            pixel_values=pv,
            image_position_ids=pos_grid,
            input_features=aud_feat,
            input_features_mask=aud_mask,
        )
        loss = F.cross_entropy(out_m["logits"], torch.tensor([1], dtype=torch.long))
        loss.backward()
        opt.step()

    # Mutate multimodal calibrators independently while leaving pure-text cal_a/cal_b untouched
    with torch.no_grad():
        graft.modality_cal.vision_cal_a.copy_(torch.tensor([0.6, 0.2, -0.3]))
        graft.modality_cal.audio_cal_a.copy_(torch.tensor([0.4, 0.1, 0.5]))
        graft.modality_cal.omni_cal_a.copy_(torch.tensor([0.5, 0.3, 0.1]))
    graft.eval()

    ckpt_dir = tmp_path / "trained_single_ckpt"
    graft.save_pretrained(ckpt_dir)

    reloaded = Herb150mGe2Graft.from_pretrained(
        ckpt_dir,
        backbone_factory=lambda cfg: _MiniUltrabertModel(
            _MiniUltrabertConfig(
                vocab_size=cfg.vocab_size,
                hidden_size=cfg.text_hidden_size,
                intermediate_size=cfg.intermediate_size,
                num_hidden_layers=cfg.num_hidden_layers,
                num_attention_heads=cfg.num_attention_heads,
            )
        ),
        vision_factory=lambda cfg: _MiniGemma4Vision(vis_dim=cfg.vision_hidden_size, in_dim=12, pooling_k=3),
        audio_factory=lambda cfg: _MiniGemma4Audio(in_dim=16, hidden_dim=cfg.audio_hidden_size, output_proj_dims=cfg.audio_output_dim),
    )
    reloaded.eval()

    # Co-batched mixed request batch: has_media_mask = [False, True, False, True]
    t0_ids = torch.randint(1, 250, (1, 16), dtype=torch.long)
    t2_ids = torch.randint(1, 250, (1, 16), dtype=torch.long)
    v1_ids = torch.randint(1, 250, (1, 14), dtype=torch.long)
    a3_ids = torch.randint(1, 250, (1, 14), dtype=torch.long)

    mixed_items = [
        {"input_ids": t0_ids, "question_span": (1, 5), "option_spans": [(6, 9), (10, 14)], "q_type": TYPE_CHOICE},
        {
            "input_ids": v1_ids,
            "question_span": (1, 5),
            "option_spans": [(6, 9), (10, 13)],
            "q_type": TYPE_NOUL,
            "pixel_values": pv,
            "image_position_ids": pos_grid,
        },
        {"input_ids": t2_ids, "question_span": (2, 6), "option_spans": [(7, 10), (11, 15)], "q_type": TYPE_NOUL},
        {
            "input_ids": a3_ids,
            "question_span": (1, 4),
            "option_spans": [(5, 8), (9, 12)],
            "q_type": TYPE_SCORE,
            "input_features": aud_feat,
            "input_features_mask": aud_mask,
        },
    ]

    reloaded.gemma4_vision.calls = 0
    reloaded.gemma4_audio.calls = 0
    with torch.no_grad():
        cobatch_out = reloaded.forward_cobatched_decisions(mixed_items, apply_calibration=True)
        # Pure-text pinned reference on items [0, 2]
        ref_pure = ref_model.forward_decisions(
            input_ids=torch.cat([t0_ids, t2_ids], dim=0),
            attention_mask=torch.ones((2, 16), dtype=torch.long),
            question_spans=[(1, 5), (2, 6)],
            option_spans=[[(6, 9), (10, 14)], [(7, 10), (11, 15)]],
            q_types=torch.tensor([TYPE_CHOICE, TYPE_NOUL]),
            apply_calibration=True,
        )

    assert cobatch_out["has_media_mask"].tolist() == [False, True, False, True]
    assert reloaded.gemma4_vision.calls == 1
    assert reloaded.gemma4_audio.calls == 1

    # Pure-text items [0, 2] in mixed batch MUST match unwrapped Herb-150M 0.000000 on BOTH logits & probs!
    for pure_batch_i, mixed_i in enumerate((0, 2)):
        assert float((cobatch_out["raw_logits"][mixed_i] - ref_pure["raw_logits"][pure_batch_i]).abs().max().item()) == 0.0
        assert float((cobatch_out["calibrated_logits"][mixed_i] - ref_pure["calibrated_logits"][pure_batch_i]).abs().max().item()) == 0.0
        assert float((cobatch_out["probs"][mixed_i] - ref_pure["probs"][pure_batch_i]).abs().max().item()) == 0.0

    # Pure-text-only batch triggers ZERO modal encoder calls
    reloaded.gemma4_vision.calls = 0
    reloaded.gemma4_audio.calls = 0
    with torch.no_grad():
        _ = reloaded.forward_cobatched_decisions([mixed_items[0], mixed_items[2]], apply_calibration=True)
    assert reloaded.gemma4_vision.calls == 0
    assert reloaded.gemma4_audio.calls == 0


# ---------------------------------------------------------------------------
# Zero-Torch CLI Contract Tests (`--plan-only` and `--preflight-audit`)
# ---------------------------------------------------------------------------


def _write_min_holdouts(tmp_path: Path) -> dict[str, Path]:
    ef = tmp_path / "eval_firewall_v1.json"
    f1k = tmp_path / "fixed-1k.jsonl"
    sg = tmp_path / "sealed_gate.jsonl"
    cm = tmp_path / "cert_manifest.jsonl"
    ef.write_text(json.dumps([{"id": "blocked_ef_1", "state": "sealed ef state", "question": "Blocked q?"}]) + "\n")
    f1k.write_text(json.dumps({"id": "blocked_f1k_1", "state": "fixed1k state", "question": "Fixed1k q?"}) + "\n")
    sg.write_text(json.dumps({"id": "blocked_sg_1", "state": "sealed gate state", "question": "Sealed gate q?"}) + "\n")
    cm.write_text(json.dumps({"id": "blocked_cm_1", "state": "cert v2 state", "question": "Cert q?"}) + "\n")
    return {"eval_firewall": ef, "fixed1k": f1k, "sealed_gate": sg, "cert_manifest": cm}


def test_cli_plan_only_zero_torch(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc = graft_cli.main(["--plan-only", "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schema_version"] == "herb.herb150m_ge2_graft_plan.v1"
    assert out["stages"] == ["stage1_projector", "stage2_modality_lora"]
    assert out["pure_text_invariant"]["expected_max_abs_diff_vs_herb150m"] == 0.0


def test_cli_preflight_audit_pass_and_fail_closed_zero_torch(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    h = _write_min_holdouts(tmp_path)
    fake_vqa = tmp_path / "qwen4_vqa_clean.parquet"
    fake_vqa.write_bytes(b"PAR1_SYNTHETIC_PARQUET_STUB")

    fake_audit = {
        "files": [str(fake_vqa)],
        "admitted": 42,
        "admitted_before_cap": 43,
        "admitted_after_cap": 42,
        "dropped_by_cap": 0,
        "dropped": 1,
        "dropped_by_reason": {"eval_firewall_match": 1},
        "admitted_before_cap_by_source": {"the_cauldron": 43},
        "admitted_after_cap_by_source": {"the_cauldron": 42},
        "dropped_by_cap_by_source": {"the_cauldron": 0},
        "by_source": {"the_cauldron": {"admitted_after_cap": 42}},
    }
    fake_rows = [{"id": "clean_1", "source": "the_cauldron"}]

    with (
        mock.patch.object(graft_cli, "resolve_parquet_files", return_value=[fake_vqa]),
        mock.patch.object(graft_cli, "load_qwen4_kd_parquet_rows", return_value=(fake_rows, fake_audit)),
    ):
        rc_ok = graft_cli.main(
            [
                "--preflight-audit",
                "--vqa-kd-parquet",
                str(fake_vqa),
                "--eval-firewall",
                str(h["eval_firewall"]),
                "--fixed1k",
                str(h["fixed1k"]),
                "--sealed-gate",
                str(h["sealed_gate"]),
                "--cert-manifest",
                str(h["cert_manifest"]),
            ]
        )
        assert rc_ok == 0
        rep_ok = json.loads(capsys.readouterr().out)
        assert rep_ok["gate_pass"] is True
        assert len(rep_ok["registry_digests"]) == 4
        assert str(fake_vqa) in rep_ok["input_files_sha256"]
        assert rep_ok["admitted_after_cap_by_source"] == {"the_cauldron": 42}

        rc_bad = graft_cli.main(
            [
                "--preflight-audit",
                "--allow-unprotected-no-firewall",
                "--vqa-kd-parquet",
                str(fake_vqa),
            ]
        )
        assert rc_bad == 2
        rep_bad = json.loads(capsys.readouterr().out)
        assert rep_bad["gate_pass"] is False
        assert "unprotected_no_firewall_override_forbidden" in rep_bad["gate_failure_reasons"]


def test_cli_preflight_audit_real_parquet_when_pyarrow_present(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    h = _write_min_holdouts(tmp_path)
    vqa_p = tmp_path / "real_vqa_sample.parquet"
    rows = [
        {
            "id": "blocked_f1k_1",
            "source": "the_cauldron",
            "modality": "vision",
            "kd_mode": "1tok_logprob",
            "valid_mass": 0.99,
            "state": "fixed1k state",
            "questions": json.dumps({"q1": {"type": "noul", "instructions": "Blocked?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q1": {"label": "true"}}),
            "image_bytes": b"\x89PNG\r\n\x1a\n" + b"\x00" * 32,
        },
        {
            "id": "clean_vqa_99",
            "source": "the_cauldron",
            "modality": "vision",
            "kd_mode": "1tok_logprob",
            "valid_mass": 0.99,
            "state": "clean state",
            "questions": json.dumps({"q1": {"type": "noul", "instructions": "Clean?", "criteria": {"false": "No", "true": "Yes"}}}),
            "gold": json.dumps({"q1": {"label": "true"}}),
            "image_bytes": b"\x89PNG\r\n\x1a\n" + b"\x11" * 32,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), str(vqa_p))

    rc = graft_cli.main(
        [
            "--preflight-audit",
            "--vqa-kd-parquet",
            str(vqa_p),
            "--eval-firewall",
            str(h["eval_firewall"]),
            "--fixed1k",
            str(h["fixed1k"]),
            "--sealed-gate",
            str(h["sealed_gate"]),
            "--cert-manifest",
            str(h["cert_manifest"]),
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["gate_pass"] is True
    assert rep["admitted_after_cap"] == 1
    assert rep["dropped"] == 1
    assert rep["admitted_after_cap_by_source"] == {"the_cauldron": 1}


def test_real_gemma4_vision_and_audio_shape_smoke() -> None:
    if not _HAS_TORCH:
        pytest.skip("torch not installed")
    try:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4VisionConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4VisionModel
    except ImportError:
        pytest.skip("transformers without Gemma4 modules")

    t_cfg = _MiniUltrabertConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
    vis_cfg = Gemma4VisionConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=12,
        patch_size=4,
        pooling_kernel_size=3,
        default_output_length=4,
        position_embedding_size=128,
    )
    aud_cfg = Gemma4AudioConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        output_proj_dims=64,
        subsampling_conv_channels=[16, 8],
        conv_kernel_size=3,
        attention_chunk_size=4,
        attention_context_left=4,
        attention_context_right=0,
    )
    graft_cfg = Herb150mGe2GraftConfig.from_component_configs(
        t_cfg,
        vis_cfg,
        aud_cfg,
        {"head_width": 16, "sab_heads": 2, "sab_ffn": 32, "scalar_mix_stride": 1},
        box_head_dim=16,
        modality_lora=ModalityLoRAConfig(rank=4, alpha=4.0),
    )
    graft = Herb150mGe2Graft(
        graft_cfg,
        backbone=_MiniUltrabertModel(t_cfg),
        gemma4_vision=Gemma4VisionModel(vis_cfg),
        gemma4_audio=Gemma4AudioModel(aud_cfg),
        attach_lora=True,
    )
    graft.eval()

    pv = torch.randn(1, 36, 3 * 4 * 4)
    pos = _make_grid_pos(6, 6).unsqueeze(0)
    aud_in = torch.randn(1, 16, 16)
    aud_m = torch.ones((1, 16), dtype=torch.bool)
    ids = torch.randint(1, 120, (1, 12), dtype=torch.long)

    with torch.no_grad():
        box_res = graft.forward_box(
            input_ids=ids,
            pixel_values=pv,
            image_position_ids=pos,
            target_box_key="img_0",
            question_span=(1, 4),
        )
        dec_res = graft.forward_decisions(
            input_ids=ids,
            question_spans=[(1, 4)],
            option_spans=[[(5, 8), (8, 11)]],
            q_types=torch.tensor([TYPE_CHOICE]),
            pixel_values=pv,
            image_position_ids=pos,
            input_features=aud_in,
            input_features_mask=aud_m,
        )
    assert box_res["box"].shape == (4,)
    assert dec_res["logits"].shape == (1, 2)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_cast_graft_precision_preserves_fp32_head_and_exact_bf16_text_parity(tmp_path: Path) -> None:
    from testforge.modeling.herb_150m_ge2_graft import cast_graft_precision

    graft, ref_bb, ref_head = _build_tiny_graft(seed=777)
    for n, p in graft.backbone.named_parameters():
        if n.endswith((".lora_A", ".lora_B")):
            p.data.normal_(0.0, 0.25)

    ref_cfg = copy.deepcopy(graft.config)
    ref_cfg.has_vision = False
    ref_cfg.has_audio = False
    ref_cfg.has_box_head = False
    ref_cfg.modality_lora = ModalityLoRAConfig(rank=0, alpha=0.0)
    ref_model = Herb150mGe2Graft(ref_cfg, backbone=ref_bb, decision_head=ref_head, attach_lora=False)
    ref_model.modality_cal.load_state_dict(graft.modality_cal.state_dict())

    cast_graft_precision(graft, device="cpu", backbone_dtype=torch.bfloat16)
    cast_graft_precision(ref_model, device="cpu", backbone_dtype=torch.bfloat16)
    ref_model.eval()
    graft.eval()

    assert graft.backbone.embed_tokens.weight.dtype == torch.bfloat16
    assert graft.gemma4_vision is not None and next(graft.gemma4_vision.parameters()).dtype == torch.bfloat16
    assert graft.gemma4_audio is not None and next(graft.gemma4_audio.parameters()).dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in graft.head.parameters())
    assert graft.box_head is not None and all(p.dtype == torch.float32 for p in graft.box_head.parameters())
    assert all(p.dtype == torch.float32 for p in graft.modality_cal.parameters())
    assert graft.vision_proj is not None and all(p.dtype == torch.float32 for p in graft.vision_proj.parameters())
    assert all(
        p.dtype == torch.float32 for n, p in graft.backbone.named_parameters() if n.endswith((".lora_A", ".lora_B"))
    )

    ids = torch.randint(1, 120, (2, 16), dtype=torch.long)
    mask = torch.ones_like(ids)
    q_spans = [(1, 5), (2, 6)]
    o_spans = [[(6, 9), (10, 14)], [(7, 10), (11, 15)]]
    qt = torch.tensor([TYPE_NOUL, TYPE_CHOICE])

    with torch.no_grad():
        ref = ref_model.forward_decisions(
            input_ids=ids,
            attention_mask=mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=qt,
        )
        got = graft.forward_decisions(
            input_ids=ids,
            attention_mask=mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=qt,
        )
    assert float((ref["raw_logits"] - got["raw_logits"]).abs().max().item()) == 0.0
    assert float((ref["calibrated_logits"] - got["calibrated_logits"]).abs().max().item()) == 0.0
    assert float((ref["probs"] - got["probs"]).abs().max().item()) == 0.0

    # Multimodal path works cleanly under mixed precision without autocast too.
    pv = torch.randn(1, 36, 12, dtype=torch.bfloat16)
    pos = _make_grid_pos(6, 6).unsqueeze(0)
    with torch.no_grad():
        mm = graft.forward_decisions(
            input_ids=ids[:1],
            question_spans=[q_spans[0]],
            option_spans=[o_spans[0]],
            q_types=qt[:1],
            pixel_values=pv,
            image_position_ids=pos,
        )
    assert mm["logits"].shape == (1, 2) and torch.isfinite(mm["logits"]).all()

    ckpt = graft.save_pretrained(tmp_path / "bf16_ckpt")
    reloaded = Herb150mGe2Graft.from_pretrained(
        ckpt,
        device="cpu",
        dtype=torch.bfloat16,
        backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
        vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
        audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
    )
    reloaded.eval()
    assert all(p.dtype == torch.float32 for p in reloaded.head.parameters())
    with torch.no_grad():
        got2 = reloaded.forward_decisions(
            input_ids=ids,
            attention_mask=mask,
            question_spans=q_spans,
            option_spans=o_spans,
            q_types=qt,
        )
    assert float((ref["raw_logits"] - got2["raw_logits"]).abs().max().item()) == 0.0


def test_vqa_option_order_remapping_ba_and_rotated(tmp_path: Path) -> None:
    """Zero-torch regression guard for PR #54 discussion_r4810684293: B,A / rotated rows never invert gold/teacher targets."""
    import scripts.train_herb_150m_ge2_graft as trainer_cli
    from testforge.training.qwen4_kd_recipe import qwen4_kd_row_to_vision_record

    img_file = tmp_path / "toy.png"
    img_file.write_bytes(b"fake-png-header")

    # Case 1: Source row defines criteria in B, A order with gold="B" and teacher favoring "B"
    row_ba = {
        "id": "ba_regression_001",
        "source": "toy_clean_vqa",
        "split": "train",
        "license_tier": "commercial_clean",
        "image_path": str(img_file),
        "valid_mass": 0.99,
        "teacher_agrees_with_gold": True,
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Which option is right?",
                "criteria": {"B": "Option Bravo", "A": "Option Alpha"},
            }
        },
        "gold": {"q1": {"label": "B"}},
        "teacher_probs": {"q1": {"B": 0.85, "A": 0.15}},
        "teacher_logits": {"q1": {"B": 2.4, "A": 0.6}},
    }
    rec = qwen4_kd_row_to_vision_record(row_ba, pack_dir=tmp_path)
    assert rec is not None
    aligned = trainer_cli.resolve_vqa_option_pairs_and_targets(rec)
    assert [k for k, _ in aligned["pairs"]] == ["A", "B"]
    assert aligned["opt_keys"] == ["A", "B"]
    assert aligned["gold_idx"] == 1
    assert aligned["gold_probs"] == [0.0, 1.0]
    assert aligned["teacher_probs"] == pytest.approx([0.15, 0.85])
    assert aligned["teacher_logits"] == pytest.approx([0.6, 2.4])

    # Case 2: Rotated source record without teacher_map (list-only remap by opt_keys)
    rotated_rec = {
        "kind": "choice",
        "options": {"C": "Charlie", "A": "Alpha", "B": "Bravo"},
        "opt_keys": ["C", "A", "B"],
        "gold_idx": 0,
        "gold_probs": [1.0, 0.0, 0.0],
        "teacher_probs": [0.7, 0.1, 0.2],
        "teacher_logits": [3.0, -1.0, 0.5],
    }
    aligned_rot = trainer_cli.resolve_vqa_option_pairs_and_targets(rotated_rec)
    assert [k for k, _ in aligned_rot["pairs"]] == ["A", "B", "C"]
    assert aligned_rot["gold_idx"] == 2
    assert aligned_rot["gold_probs"] == [0.0, 0.0, 1.0]
    assert aligned_rot["teacher_probs"] == [0.1, 0.2, 0.7]
    assert aligned_rot["teacher_logits"] == [-1.0, 0.5, 3.0]

    # Case 3: Noul with reversed ["true", "false"] source order aligns strictly to ["false", "true"]
    noul_rev = {
        "kind": "noul",
        "options": {"true": "Yes", "false": "No"},
        "opt_keys": ["true", "false"],
        "gold_idx": 0,
        "gold_probs": [1.0, 0.0],
        "teacher_probs": [0.92, 0.08],
        "teacher_logits": [2.2, -0.2],
    }
    aligned_noul = trainer_cli.resolve_vqa_option_pairs_and_targets(noul_rev)
    assert [k for k, _ in aligned_noul["pairs"]] == ["false", "true"]
    assert aligned_noul["gold_idx"] == 1
    assert aligned_noul["gold_probs"] == [0.0, 1.0]
    assert aligned_noul["teacher_probs"] == [0.08, 0.92]
    assert aligned_noul["teacher_logits"] == [-0.2, 2.2]


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_mm_head_pure_text_bit_invariance_and_cobatch_isolation(tmp_path: Path) -> None:
    """Randomized/trained ``mm_head`` must have 0.000000 effect on solo or co-batched pure-text outputs."""
    graft, ref_bb, ref_head = _build_tiny_graft(seed=909)
    assert graft.mm_head is not None
    for n, p in graft.backbone.named_parameters():
        if n.endswith((".lora_A", ".lora_B")):
            p.data.normal_(0.0, 0.3)

    # Aggressively perturb every parameter in mm_head away from self.head.
    with torch.no_grad():
        for p in graft.mm_head.parameters():
            p.add_(torch.randn_like(p) * 0.75)

    ref_cfg = copy.deepcopy(graft.config)
    ref_cfg.has_vision = False
    ref_cfg.has_audio = False
    ref_cfg.has_box_head = False
    ref_cfg.has_mm_head = False
    ref_cfg.modality_lora = ModalityLoRAConfig(rank=0, alpha=0.0)
    ref_model = Herb150mGe2Graft(ref_cfg, backbone=ref_bb, decision_head=ref_head, attach_lora=False)
    ref_model.modality_cal.load_state_dict(graft.modality_cal.state_dict())
    graft.eval()
    ref_model.eval()

    ids_a = torch.randint(1, 120, (1, 16), dtype=torch.long)
    ids_b = torch.randint(1, 120, (1, 16), dtype=torch.long)
    mask = torch.ones_like(ids_a)
    q_sp = (1, 5)
    o_sp = [(6, 9), (10, 14)]
    qt_a = torch.tensor([TYPE_NOUL])
    qt_b = torch.tensor([TYPE_CHOICE])
    pv = torch.randn(1, 36, 12)
    pos = _make_grid_pos(6, 6).unsqueeze(0)
    aud_in = torch.randn(1, 16, 16)
    aud_m = torch.ones((1, 16), dtype=torch.bool)

    with torch.no_grad():
        ref_a = ref_model.forward_decisions(input_ids=ids_a, attention_mask=mask, question_spans=[q_sp], option_spans=[o_sp], q_types=qt_a, apply_calibration=True)
        ref_ab = ref_model.forward_decisions(
            input_ids=torch.cat([ids_a, ids_b], dim=0),
            attention_mask=torch.cat([mask, mask], dim=0),
            question_spans=[q_sp, q_sp],
            option_spans=[o_sp, o_sp],
            q_types=torch.tensor([TYPE_NOUL, TYPE_CHOICE]),
            apply_calibration=True,
        )
        solo_a = graft.forward_decisions(input_ids=ids_a, attention_mask=mask, question_spans=[q_sp], option_spans=[o_sp], q_types=qt_a, apply_calibration=True)

        cb = graft.forward_cobatched_decisions(
            [
                {"input_ids": ids_a, "attention_mask": mask, "question_span": q_sp, "option_spans": o_sp, "q_type": TYPE_NOUL},
                {"input_ids": ids_b, "question_span": q_sp, "option_spans": o_sp, "q_type": TYPE_CHOICE, "pixel_values": pv, "image_position_ids": pos},
                {"input_ids": ids_b, "attention_mask": mask, "question_span": q_sp, "option_spans": o_sp, "q_type": TYPE_CHOICE},
                {"input_ids": ids_a, "question_span": q_sp, "option_spans": o_sp, "q_type": TYPE_NOUL, "input_features": aud_in, "input_features_mask": aud_m},
            ],
            apply_calibration=True,
        )
        # Multimodal route strictly reads mm_head, so perturbing mm_head changes vision logits!
        mm_before = graft.forward_decisions(input_ids=ids_b, question_spans=[q_sp], option_spans=[o_sp], q_types=qt_b, pixel_values=pv, image_position_ids=pos)["raw_logits"].clone()
        for p in graft.mm_head.parameters():
            p.mul_(1.5)
        mm_after = graft.forward_decisions(input_ids=ids_b, question_spans=[q_sp], option_spans=[o_sp], q_types=qt_b, pixel_values=pv, image_position_ids=pos)["raw_logits"].clone()

    assert float((ref_a["raw_logits"] - solo_a["raw_logits"]).abs().max().item()) == 0.0
    assert float((ref_ab["calibrated_logits"][0:1] - cb["calibrated_logits"][0:1, :2]).abs().max().item()) == 0.0
    assert float((ref_ab["probs"][0:1] - cb["probs"][0:1, :2]).abs().max().item()) == 0.0
    assert float((ref_ab["calibrated_logits"][1:2] - cb["calibrated_logits"][2:3, :2]).abs().max().item()) == 0.0
    assert float((ref_ab["probs"][1:2] - cb["probs"][2:3, :2]).abs().max().item()) == 0.0
    assert float((mm_after - mm_before).abs().max().item()) > 1e-4

    # Save & reload preserves mm_head.* and pure-text 0.000000 parity.
    ckpt = graft.save_pretrained(tmp_path / "v2_mm_ckpt")
    cfg_json = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["has_mm_head"] is True
    reloaded = Herb150mGe2Graft.from_pretrained(
        ckpt,
        device="cpu",
        backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
        vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
        audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
    )
    reloaded.eval()
    assert reloaded.mm_head is not None
    with torch.no_grad():
        got_re = reloaded.forward_decisions(input_ids=ids_a, attention_mask=mask, question_spans=[q_sp], option_spans=[o_sp], q_types=qt_a, apply_calibration=True)
    assert float((ref_a["probs"] - got_re["probs"]).abs().max().item()) == 0.0


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_mm_head_grad_flow_zero_text_head_grad_and_v1_compat(tmp_path: Path) -> None:
    """Verify ``mm_head`` receives grads while ``self.head`` gets None, plus v1 checkpoint load compat."""
    graft, _, _ = _build_tiny_graft(seed=808)
    assert graft.mm_head is not None
    frozen_head_snap = {n: p.detach().clone() for n, p in graft.head.named_parameters()}
    pv = torch.randn(1, 36, 12)
    pos = _make_grid_pos(6, 6).unsqueeze(0)
    aud_in = torch.randn(1, 16, 16)
    aud_m = torch.ones((1, 16), dtype=torch.bool)
    ids = torch.randint(1, 120, (1, 16), dtype=torch.long)

    for st in ("stage1_projector", "stage2_modality_lora"):
        graft.configure_training_stage(st)
        graft.train()
        optim = torch.optim.AdamW(graft.build_optimizer_param_groups(lr_mm_head=1e-3))
        optim.zero_grad(set_to_none=True)
        l1 = graft.forward_decisions(
            input_ids=ids, question_spans=[(1, 5)], option_spans=[[(6, 9), (10, 14)]], q_types=torch.tensor([TYPE_CHOICE]), pixel_values=pv, image_position_ids=pos
        )["raw_logits"].sum()
        l2 = graft.forward_decisions(
            input_ids=ids, question_spans=[(1, 5)], option_spans=[[(6, 9), (10, 14)]], q_types=torch.tensor([TYPE_NOUL]), input_features=aud_in, input_features_mask=aud_m
        )["raw_logits"].sum()
        (l1 + l2).backward()
        assert all(p.grad is None for p in graft.head.parameters())
        assert graft.modality_cal.cal_a.grad is None and graft.modality_cal.cal_b.grad is None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in graft.mm_head.parameters())
        optim.step()
        for n, prev in frozen_head_snap.items():
            assert torch.equal(dict(graft.head.named_parameters())[n].detach(), prev)

    # V1 checkpoint backwards compatibility (no `has_mm_head` in config.json, no `mm_head.*` tensors).
    from safetensors.torch import load_file, save_file

    v1_dir = graft.save_pretrained(tmp_path / "v1_compat_ckpt")
    raw_cfg = json.loads((v1_dir / "config.json").read_text(encoding="utf-8"))
    raw_cfg.pop("has_mm_head", None)
    (v1_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
    raw_sd = load_file(str(v1_dir / "model.safetensors"))
    v1_sd = {k: v for k, v in raw_sd.items() if not k.startswith("mm_head.")}
    save_file(v1_sd, str(v1_dir / "model.safetensors"))

    re_v1 = Herb150mGe2Graft.from_pretrained(
        v1_dir,
        device="cpu",
        backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
        vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
        audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
    )
    assert re_v1.config.has_mm_head is False
    assert re_v1.mm_head is None
    with torch.no_grad():
        out_t = re_v1.forward_decisions(input_ids=ids, question_spans=[(1, 5)], option_spans=[[(6, 9), (10, 14)]], q_types=torch.tensor([TYPE_CHOICE]))
        out_v = re_v1.forward_decisions(input_ids=ids, question_spans=[(1, 5)], option_spans=[[(6, 9), (10, 14)]], q_types=torch.tensor([TYPE_CHOICE]), pixel_values=pv, image_position_ids=pos)
    assert out_t["logits"].shape == (1, 2) and out_v["logits"].shape == (1, 2)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_fixed1k_parity_verifier_fails_closed_on_nan_empty_and_missing_cobatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail-closed parity verifier must reject NaN logits, empty/skipped coverage, and skipped co-batching."""
    import scripts.eval_herb_150m_ge2_graft as eval_cli

    graft, ref_bb, ref_head = _build_tiny_graft(seed=616)
    graft.eval()
    ref_bb.eval()
    ref_head.eval()

    class _MiniBBWithHiddenStates:
        def __init__(self, bb: nn.Module, helper_graft: Herb150mGe2Graft) -> None:
            self._bb = bb
            self._helper = helper_graft

        def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool = True) -> Any:
            res = self._helper.forward_text_backbone(input_ids=input_ids, attention_mask=attention_mask, has_media=False)
            n_l = len(self._bb.layers)
            hs = [res["last_hidden_state"]] * (n_l + 1)
            for li, ten in res["captured_layers"].items():
                hs[li + 1] = ten
            return type("Out", (), {"hidden_states": tuple(hs), "last_hidden_state": res["last_hidden_state"]})()

    ref_cfg = copy.deepcopy(graft.config)
    ref_cfg.has_vision = False
    ref_cfg.has_audio = False
    ref_cfg.has_box_head = False
    ref_cfg.has_mm_head = False
    ref_cfg.modality_lora = ModalityLoRAConfig(rank=0, alpha=0.0)
    ref_helper = Herb150mGe2Graft(ref_cfg, backbone=ref_bb, decision_head=ref_head, attach_lora=False).eval()
    ref_adapter = _MiniBBWithHiddenStates(ref_bb, ref_helper)

    monkeypatch.setattr(
        eval_cli,
        "_load_independent_herb150m_ref",
        lambda *_a, **_k: (ref_adapter, ref_head, graft.modality_cal.cal_a, graft.modality_cal.cal_b),
    )

    class _DummyTokenizer:
        def __call__(self, text: str, return_offsets_mapping: bool = True, truncation: bool = True, max_length: int = 2048, return_tensors: str = "pt") -> dict[str, Any]:
            toks = [((ord(ch) % 90) + 10) for ch in text[: int(max_length)]]
            offs = [(i, i + 1) for i in range(len(toks))]
            return {
                "input_ids": torch.tensor([toks], dtype=torch.long),
                "offset_mapping": torch.tensor([offs], dtype=torch.long),
            }

    tok = _DummyTokenizer()
    media_payloads = (
        {"pixel_values": torch.randn(1, 36, 12), "image_position_ids": _make_grid_pos(6, 6).unsqueeze(0)},
        {"input_features": torch.randn(1, 16, 16), "input_features_mask": torch.ones((1, 16), dtype=torch.bool)},
    )

    # 1. Valid 2-row file passes with exact 0.0 solo + co-batch reference parity
    valid_path = tmp_path / "valid.jsonl"
    valid_rows = [
        {"state": "s1", "questions": {"q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}}},
        {"state": "s2", "questions": {"q2": {"type": "noul", "instructions": "Ok?", "criteria": {"false": "No", "true": "Yes"}}}},
    ]
    valid_path.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")
    ok_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=valid_path, device=torch.device("cpu"), cobatch_media_payloads=media_payloads
    )
    assert ok_rep["parity_pass"] is True
    assert ok_rep["cobatch_checked"] is True
    assert ok_rep["cobatched_ref_max_diff_raw_logits"] == 0.0
    assert ok_rep["cobatched_ref_max_diff_calibrated_logits"] == 0.0
    assert ok_rep["cobatched_ref_max_diff_probs"] == 0.0

    # 1b. Empty noul criteria={} falls back cleanly to false/true without skipping rows or questions!
    empty_noul_path = tmp_path / "empty_noul.jsonl"
    empty_noul_row = {
        "id": "56:cross_domain_legit_0110",
        "state": "Analyze the email.",
        "questions": {
            "sig_domain_mismatch": {"type": "noul", "instructions": "Mismatch?", "criteria": {}},
            "sig_free_hosting": {"type": "noul", "instructions": "Free hosting?", "criteria": {}},
        },
    }
    empty_noul_path.write_text(json.dumps(empty_noul_row) + "\n", encoding="utf-8")
    noul_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=empty_noul_path, device=torch.device("cpu"), cobatch_media_payloads=media_payloads
    )
    assert noul_rep["rows_checked"] == 1 and noul_rep["questions_checked"] == 2 and noul_rep["questions_skipped"] == 0
    assert noul_rep["coverage_ok"] is True and noul_rep["parity_pass"] is True

    # 2. Missing/skipped co-batch check fails closed!
    no_cb_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=valid_path, device=torch.device("cpu"), eg2_proc=None, cobatch_media_payloads=None
    )
    assert no_cb_rep["cobatch_checked"] is False
    assert no_cb_rep["parity_pass"] is False

    # 3. Empty file AND skipped-row fixtures fail closed!
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    empty_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=empty_path, device=torch.device("cpu"), cobatch_media_payloads=media_payloads
    )
    assert empty_rep["coverage_ok"] is False and empty_rep["parity_pass"] is False

    skipped_path = tmp_path / "skipped.jsonl"
    skipped_path.write_text(
        json.dumps(valid_rows[0]) + "\n" + json.dumps({"state": "empty_qs", "questions": {}}) + "\n",
        encoding="utf-8",
    )
    skip_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=skipped_path, device=torch.device("cpu"), cobatch_media_payloads=media_payloads
    )
    assert skip_rep["rows_skipped"] == 1 and skip_rep["coverage_ok"] is False and skip_rep["parity_pass"] is False

    # 4. NaN logits fixture fails closed!
    orig_fd = graft.forward_decisions

    def _nan_fd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_fd(*args, **kwargs)
        if not kwargs.get("pixel_values") and not kwargs.get("input_features"):
            out["raw_logits"] = out["raw_logits"].clone()
            out["raw_logits"][0, 0] = float("nan")
        return out

    monkeypatch.setattr(graft, "forward_decisions", _nan_fd)
    nan_rep = eval_cli.verify_fixed1k_pure_text_invariance(
        graft, tok, herb150m_dir=tmp_path, fixed1k_path=valid_path, device=torch.device("cpu"), cobatch_media_payloads=media_payloads
    )
    assert nan_rep["non_finite_count"] >= 1 and nan_rep["parity_pass"] is False


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_v1_init_ckpt_upgrades_cleanly_to_mm_head_and_rejects_mismatch(tmp_path: Path) -> None:
    """Verify `--init-ckpt` v1 -> `--has-mm-head` upgrades cleanly from `self.head` and fails closed on mismatch."""
    from safetensors.torch import load_file, save_file

    graft, _, _ = _build_tiny_graft(seed=909)
    ckpt_v1 = graft.save_pretrained(tmp_path / "v1_ckpt")
    cfg = json.loads((ckpt_v1 / "config.json").read_text(encoding="utf-8"))
    cfg["has_mm_head"] = False
    (ckpt_v1 / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    sd_raw = load_file(str(ckpt_v1 / "model.safetensors"))
    sd_v1 = {k: v for k, v in sd_raw.items() if not k.startswith("mm_head.")}
    save_file(sd_v1, str(ckpt_v1 / "model.safetensors"))

    re_up = Herb150mGe2Graft.from_pretrained(
        ckpt_v1,
        device="cpu",
        has_mm_head=True,
        backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
        vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
        audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
    )
    assert re_up.config.has_mm_head is True
    assert re_up.mm_head is not None
    head_sd = re_up.head.state_dict()
    mm_sd = re_up.mm_head.state_dict()
    assert set(head_sd.keys()) == set(mm_sd.keys()) and len(mm_sd) > 0
    for k, hv in head_sd.items():
        assert torch.equal(mm_sd[k], hv), f"mm_head.{k} was not initialized from self.head.{k}"

    for st in ("stage1_projector", "stage2_modality_lora"):
        re_up.configure_training_stage(st)
        pgs = re_up.build_optimizer_param_groups(lr_mm_head=1e-3)
        opt_ids = {id(p) for g in pgs for p in g["params"]}
        assert all(id(p) in opt_ids and p.requires_grad for p in re_up.mm_head.parameters())
        assert all((id(p) not in opt_ids) and (not p.requires_grad) for p in re_up.head.parameters())

    # Strict failure when v2 checkpoint with mm_head.* is loaded with has_mm_head=False
    ckpt_v2 = graft.save_pretrained(tmp_path / "v2_ckpt")
    with pytest.raises(ValueError, match="contains mm_head"):
        Herb150mGe2Graft.from_pretrained(
            ckpt_v2,
            device="cpu",
            has_mm_head=False,
            strict=True,
            backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
            vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
            audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
        )

    # Strict failure on corrupt v1 checkpoint missing unrelated keys even when upgrading mm_head
    bad_v1_dir = tmp_path / "bad_v1_ckpt"
    bad_v1_dir.mkdir()
    (bad_v1_dir / "config.json").write_text((ckpt_v1 / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    save_file({k: v for k, v in sd_v1.items() if not k.startswith("vision_proj.")}, str(bad_v1_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="strict state_dict verification"):
        Herb150mGe2Graft.from_pretrained(
            bad_v1_dir,
            device="cpu",
            has_mm_head=True,
            strict=True,
            backbone_factory=lambda _c: _MiniUltrabertModel(_MiniUltrabertConfig()),
            vision_factory=lambda c: _MiniGemma4Vision(vis_dim=c.vision_hidden_size, in_dim=12, pooling_k=c.vision_pooling_kernel_size),
            audio_factory=lambda c: _MiniGemma4Audio(in_dim=16, hidden_dim=32, output_proj_dims=c.audio_output_dim),
        )


def test_box_hard_neg_swap_removed_from_cli_and_plan() -> None:
    """Verify invalid cross-row ID-only Photo Box donor swap flag is permanently removed."""
    parser = graft_cli.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--box-hard-neg-swap-prob", "0.15"])
    args = parser.parse_args(["--plan-only"])
    plan = graft_cli._build_plan_dict(args)
    assert plan["regularizers"]["box_donor_swap_enabled"] is False
    assert "box_hard_neg_swap_prob" not in json.dumps(plan)


def test_photo_box_disjoint_partition_groups_by_scene_coco_and_media_sha(tmp_path: Path) -> None:
    """Verify scene/COCO family and byte-identical media never straddle Photo Box train and dev splits."""
    rows: list[dict[str, Any]] = []
    # Family 101 has both present and absent sharing coco_image_id -> MUST stay together
    sc_101_a = tmp_path / "sc_101_a.bin"
    sc_101_b = tmp_path / "sc_101_b.bin"
    sc_101_a.write_bytes(b"SCENE_101_A_BYTES")
    sc_101_b.write_bytes(b"SCENE_101_B_BYTES")
    ex_101_pos = tmp_path / "ex_101_pos.bin"
    ex_101_neg = tmp_path / "ex_101_neg.bin"
    ex_101_pos.write_bytes(b"EX_101_POS")
    ex_101_neg.write_bytes(b"EX_101_NEG")
    rows.append({"id": "r_101_pos", "coco_image_id": 101, "present": True, "gt_box": [0.1, 0.1, 0.4, 0.4], "image_paths": [str(sc_101_a), str(ex_101_pos)]})
    rows.append({"id": "r_101_neg", "coco_image_id": 101, "present": False, "gt_box": None, "image_paths": [str(sc_101_b), str(ex_101_neg)]})

    # Two distinct filenames sharing IDENTICAL scene bytes -> MUST stay together
    dup_bytes = b"IDENTICAL_SCENE_PAYLOAD_999"
    for tag, pres in (("dup0", True), ("dup1", False)):
        sp = tmp_path / f"{tag}_scene.bin"
        ep = tmp_path / f"{tag}_ex.bin"
        sp.write_bytes(dup_bytes)
        ep.write_bytes(f"EX_{tag}".encode())
        rows.append({"id": f"r_{tag}", "present": pres, "gt_box": [0.2, 0.2, 0.5, 0.5] if pres else None, "image_paths": [str(sp), str(ep)]})

    # 8 additional distinct scenes (4 pos, 4 neg)
    for k in range(8):
        sp = tmp_path / f"uniq_sc_{k}.bin"
        ep = tmp_path / f"uniq_ex_{k}.bin"
        sp.write_bytes(f"UNIQ_SC_{k}".encode())
        ep.write_bytes(f"UNIQ_EX_{k}".encode())
        pres = (k % 2 == 0)
        rows.append({"id": f"r_uniq_{k}", "coco_image_id": 1000 + k, "present": pres, "gt_box": [0.1, 0.1, 0.3, 0.3] if pres else None, "image_paths": [str(sp), str(ep)]})

    train_rows, dev_rows, audit = graft_cli.partition_photo_box_train_dev_disjoint(
        rows, dev_pos=2, dev_neg=2, seed=20261219, base_dir=tmp_path
    )
    assert audit["disjoint_ok"] is True
    assert audit["overlap_family_key_count"] == 0
    assert audit["overlap_media_sha256_count"] == 0
    assert len(train_rows) + len(dev_rows) == len(rows)

    train_ids = {r["id"] for r in train_rows}
    dev_ids = {r["id"] for r in dev_rows}
    assert ("r_101_pos" in dev_ids) == ("r_101_neg" in dev_ids)
    assert ("r_dup0" in dev_ids) == ("r_dup1" in dev_ids)
    assert train_ids.isdisjoint(dev_ids)

    # Leakage verification raises cleanly when shared scene bytes cross splits
    cert_leak = [{"case_id": "cert_leak_0", "scene_path": str(tmp_path / "leak_copy.bin"), "exemplar_path": str(tmp_path / "uniq_ex_0.bin")}]
    first_dev_sc = Path(dev_rows[0]["image_paths"][0]).read_bytes()
    (tmp_path / "leak_copy.bin").write_bytes(first_dev_sc)
    with pytest.raises(ValueError, match="Photo Box split leakage"):
        graft_cli.verify_photo_split_disjointness(dev_rows, cert_leak, name_a="dev", name_b="cert", raise_on_overlap=True)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_eval_photo_box_dev_transfer_frozen_threshold_and_cp95(tmp_path: Path) -> None:
    """Verify disjoint dev -> frozen `tau_photo_dev_0fp` -> `real_box_cert_v2` recall & CP95 UCB."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import eval_herb_150m_ge2_graft as eval_cli

    def _mk_rows(prefix: str, n_pos: int, n_neg: int) -> list[dict[str, Any]]:
        out = []
        for idx in range(n_pos + n_neg):
            sc = tmp_path / f"{prefix}_sc_{idx}.bin"
            ex = tmp_path / f"{prefix}_ex_{idx}.bin"
            sc.write_bytes(f"{prefix}_SCENE_{idx}".encode())
            ex.write_bytes(f"{prefix}_EXEMPLAR_{idx}".encode())
            pres = idx < n_pos
            out.append(
                {
                    "id": f"{prefix}_{idx}",
                    "coco_image_id": f"{prefix}_{idx}",
                    "present": pres,
                    "gt_box": [0.1, 0.1, 0.6, 0.6] if pres else None,
                    "image_paths": [str(sc), str(ex)],
                    "state": "<image> <image>",
                    "question": "Locate target.",
                }
            )
        return out

    train_rows = _mk_rows("tr", 4, 4)
    dev_rows = _mk_rows("dev", 10, 10)
    train_pq = tmp_path / "photo_train.parquet"
    dev_pq = tmp_path / "photo_dev.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), str(train_pq))
    pq.write_table(pa.Table.from_pylist(dev_rows), str(dev_pq))

    graft, _, _ = _build_tiny_graft(seed=919)
    ckpt_dir = graft.save_pretrained(tmp_path / "certified_ckpt")
    graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=ckpt_dir,
        train_rows=train_rows,
        dev_rows=dev_rows,
        train_parquet_paths=[train_pq],
        dev_parquet=dev_pq,
        split_audit={"disjoint_ok": True},
    )

    cert_dir = tmp_path / "real_box_cert_v2"
    cert_dir.mkdir()
    real_cases = []
    real_recs = []
    # 160 present (144 well-calibrated above tau, 16 below) + 320 absent (all strictly below tau -> 0/320 FP)
    for i in range(480):
        pres = i < 160
        sc = cert_dir / f"cert_sc_{i}.bin"
        ex = cert_dir / f"cert_ex_{i}.bin"
        sc.write_bytes(f"CERT_SCENE_{i}".encode())
        ex.write_bytes(f"CERT_EXEMPLAR_{i}".encode())
        real_cases.append({"case_id": f"cert_{i}", "coco_image_id": f"cert_{i}", "scene_path": str(sc), "exemplar_path": str(ex), "present": pres})
        if pres:
            logit = 2.0 if i < 144 else -1.0
            iou = 0.8 if i < 144 else 0.7
        else:
            logit = 0.2
            iou = 0.0
        real_recs.append(
            {
                "case_id": f"cert_{i}",
                "present": pres,
                "difficulty": "easy" if pres else "absent",
                "iou": iou,
                "point_in": True if pres else False,
                "conf_logit": logit,
                "confidence": 1.0 / (1.0 + math.exp(-logit)),
                "mask_max": 0.9 if pres else 0.1,
                "mask_mean": 0.5 if pres else 0.05,
            }
        )

    def _mock_dev_scorer(cases: list[dict[str, Any]], _bdir: Path) -> list[dict[str, Any]]:
        recs = []
        for c in cases:
            pres = bool(c["present"])
            logit = 2.5 if pres else 1.0
            recs.append(
                {
                    "case_id": c["case_id"],
                    "present": pres,
                    "difficulty": "photo_dev",
                    "iou": 0.85 if pres else 0.0,
                    "point_in": pres,
                    "conf_logit": logit,
                    "confidence": 1.0 / (1.0 + math.exp(-logit)),
                    "mask_max": 0.9 if pres else 0.1,
                    "mask_mean": 0.5 if pres else 0.05,
                }
            )
        return recs

    xfer = eval_cli.evaluate_photo_box_dev_transfer(
        photo_box_dev_parquet=dev_pq,
        photo_box_parquet=train_pq,
        real_cases=real_cases,
        real_dir=cert_dir,
        real_recs=real_recs,
        ckpt_dir=ckpt_dir,
        certification_mode=True,
        scorer_fn=_mock_dev_scorer,
        dev_pos=10,
        dev_neg=10,
    )
    assert xfer is not None
    assert xfer["cert_valid"] is True
    assert xfer["diagnostic_only_unverified_split"] is False
    assert xfer["provenance"]["effective_train_overlap_count"] == 0
    assert xfer["disjointness_audit"]["vs_real_box_cert_v2"]["disjoint_ok"] is True
    assert xfer["disjointness_audit"]["vs_photo_box_train"]["cert_valid"] is True
    summ = xfer["tau_photo_dev_0fp_summary"]
    assert summ["cert_valid"] is True
    assert summ["diagnostic_only_unverified_split"] is False
    assert summ["threshold_logit"] > 1.0
    assert summ["absent_fp_count"] == "0/320"
    assert summ["absent_fp_cp95_upper"] < 0.01
    assert summ["present_recall_iou50"] == pytest.approx(0.9, abs=1e-4)
    assert summ["present_accept_rate"] == pytest.approx(0.9, abs=1e-4)

    # Inject cert leakage into dev parquet -> must fail closed even in diagnostic mode!
    bad_dev = _mk_rows("dev", 5, 5)
    bad_dev[0]["coco_image_id"] = "cert_0"
    bad_dev_pq = tmp_path / "bad_photo_dev.parquet"
    pq.write_table(pa.Table.from_pylist(bad_dev), str(bad_dev_pq))
    with pytest.raises(ValueError, match="Photo Box split leakage"):
        eval_cli.evaluate_photo_box_dev_transfer(
            photo_box_dev_parquet=bad_dev_pq,
            photo_box_parquet=train_pq,
            real_cases=real_cases,
            real_dir=cert_dir,
            real_recs=real_recs,
            ckpt_dir=ckpt_dir,
            certification_mode=False,
            scorer_fn=_mock_dev_scorer,
            dev_pos=5,
            dev_neg=5,
        )


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_photo_box_split_receipt_certification_fails_closed_on_train_leak_tamper_or_diagnostic_recarve(
    tmp_path: Path,
) -> None:
    """Prove certification rejects missing/tampered receipts, checkpoint train overlaps, and local re-carves."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import eval_herb_150m_ge2_graft as eval_cli

    def _mk_rows(prefix: str, n_pos: int, n_neg: int) -> list[dict[str, Any]]:
        out = []
        for idx in range(n_pos + n_neg):
            sc = tmp_path / f"{prefix}_sc_{idx}.bin"
            ex = tmp_path / f"{prefix}_ex_{idx}.bin"
            sc.write_bytes(f"{prefix}_SC_{idx}".encode())
            ex.write_bytes(f"{prefix}_EX_{idx}".encode())
            pres = idx < n_pos
            out.append(
                {
                    "id": f"{prefix}_{idx}",
                    "coco_image_id": f"{prefix}_coco_{idx}",
                    "present": pres,
                    "gt_box": [0.1, 0.1, 0.5, 0.5] if pres else None,
                    "image_paths": [str(sc), str(ex)],
                    "state": "<image> <image>",
                    "question": "Locate target.",
                }
            )
        return out

    # Checkpoint trained on BOTH `ckpt_train_rows` + `secret_overlap_row` (simulating a dev row actually in training pool)
    ckpt_train_rows = _mk_rows("tr", 4, 4)
    local_dev_rows = _mk_rows("dev", 4, 4)
    raw_all_rows = ckpt_train_rows + local_dev_rows

    train_pq = tmp_path / "train.parquet"
    dev_pq = tmp_path / "dev.parquet"
    raw_all_pq = tmp_path / "raw_all.parquet"
    pq.write_table(pa.Table.from_pylist(ckpt_train_rows), str(train_pq))
    pq.write_table(pa.Table.from_pylist(local_dev_rows), str(dev_pq))
    pq.write_table(pa.Table.from_pylist(raw_all_rows), str(raw_all_pq))

    cert_dir = tmp_path / "real_box_cert_v2"
    cert_dir.mkdir()
    real_cases = []
    real_recs = []
    for i in range(6):
        pres = i < 3
        sc = cert_dir / f"c_sc_{i}.bin"
        ex = cert_dir / f"c_ex_{i}.bin"
        sc.write_bytes(f"C_SC_{i}".encode())
        ex.write_bytes(f"C_EX_{i}".encode())
        real_cases.append({"case_id": f"c_{i}", "coco_image_id": f"c_coco_{i}", "scene_path": str(sc), "exemplar_path": str(ex), "present": pres})
        real_recs.append(
            {
                "case_id": f"c_{i}",
                "present": pres,
                "difficulty": "easy" if pres else "absent",
                "iou": 0.8 if pres else 0.0,
                "point_in": pres,
                "conf_logit": 2.0 if pres else 0.1,
                "confidence": 0.88 if pres else 0.52,
                "mask_max": 0.9 if pres else 0.1,
                "mask_mean": 0.5 if pres else 0.05,
            }
        )

    def _scorer(cases: list[dict[str, Any]], _bdir: Path) -> list[dict[str, Any]]:
        return [
            {
                "case_id": c["case_id"],
                "present": bool(c["present"]),
                "difficulty": "photo_dev",
                "iou": 0.85 if c["present"] else 0.0,
                "point_in": bool(c["present"]),
                "conf_logit": 2.5 if c["present"] else 1.0,
                "confidence": 0.92 if c["present"] else 0.73,
                "mask_max": 0.9,
                "mask_mean": 0.5,
            }
            for c in cases
        ]

    graft, _, _ = _build_tiny_graft(seed=929)
    ckpt_no_receipt = graft.save_pretrained(tmp_path / "ckpt_no_receipt")

    # 1. Certification rejects local re-carve without training receipt!
    with pytest.raises(ValueError, match="diagnostic-only"):
        eval_cli.evaluate_photo_box_dev_transfer(
            photo_box_dev_parquet=None,
            photo_box_parquet=raw_all_pq,
            real_cases=real_cases,
            real_dir=cert_dir,
            real_recs=real_recs,
            ckpt_dir=ckpt_no_receipt,
            certification_mode=True,
            scorer_fn=_scorer,
            dev_pos=3,
            dev_neg=3,
        )

    # 2. Explicit diagnostic re-carve IS allowed ONLY with diagnostic_only_unverified_split=True & cert_valid=False!
    diag_xfer = eval_cli.evaluate_photo_box_dev_transfer(
        photo_box_dev_parquet=None,
        photo_box_parquet=raw_all_pq,
        real_cases=real_cases,
        real_dir=cert_dir,
        real_recs=real_recs,
        ckpt_dir=ckpt_no_receipt,
        certification_mode=False,
        scorer_fn=_scorer,
        dev_pos=3,
        dev_neg=3,
    )
    assert diag_xfer is not None
    assert diag_xfer["cert_valid"] is False
    assert diag_xfer["diagnostic_only_unverified_split"] is True
    assert diag_xfer["tau_photo_dev_0fp_summary"]["cert_valid"] is False

    # 3. Certification rejects standalone dev_parquet when checkpoint lacks photo_box_split_receipt.json
    with pytest.raises(ValueError, match="requires training-produced photo_box_split_receipt.json"):
        eval_cli.evaluate_photo_box_dev_transfer(
            photo_box_dev_parquet=dev_pq,
            photo_box_parquet=train_pq,
            real_cases=real_cases,
            real_dir=cert_dir,
            real_recs=real_recs,
            ckpt_dir=ckpt_no_receipt,
            certification_mode=True,
            scorer_fn=_scorer,
            dev_pos=4,
            dev_neg=4,
        )

    # 4. Issue valid receipt bound to `ckpt_with_receipt`, then tamper receipt / dev Parquet / copy to another checkpoint
    ckpt_with_receipt = graft.save_pretrained(tmp_path / "ckpt_with_receipt")
    graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=ckpt_with_receipt,
        train_rows=ckpt_train_rows,
        dev_rows=local_dev_rows,
        train_parquet_paths=[train_pq],
        dev_parquet=dev_pq,
        split_audit={"disjoint_ok": True},
    )

    # 4a. Copied receipt on a DIFFERENT checkpoint fails config/safetensors binding check!
    graft_other, _, _ = _build_tiny_graft(seed=930)
    ckpt_other = graft_other.save_pretrained(tmp_path / "ckpt_other")
    (ckpt_other / "photo_box_split_receipt.json").write_text(
        (ckpt_with_receipt / "photo_box_split_receipt.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eval_cli.evaluate_photo_box_dev_transfer(
            photo_box_dev_parquet=dev_pq,
            photo_box_parquet=train_pq,
            real_cases=real_cases,
            real_dir=cert_dir,
            real_recs=real_recs,
            ckpt_dir=ckpt_other,
            certification_mode=True,
            scorer_fn=_scorer,
            dev_pos=4,
            dev_neg=4,
        )

    # 4b. Simulating a dev row that WAS actually inside the checkpoint's training pool (via extra_train_family_hashes),
    # even though `train_pq` and `dev_pq` look disjoint locally!
    ckpt_leaked_hist = graft.save_pretrained(tmp_path / "ckpt_leaked_hist")
    leaked_hashes = graft_cli.photo_identity_token_hashes(local_dev_rows[0], base_dir=tmp_path)
    # Build receipt with leaked hash in `effective_train_family_hashes` (bypassing build guard to simulate legacy/forged or cross-stage pool)
    clean_receipt_p = graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=ckpt_leaked_hist,
        train_rows=ckpt_train_rows,
        dev_rows=local_dev_rows,
        train_parquet_paths=[train_pq],
        dev_parquet=dev_pq,
        split_audit={"disjoint_ok": True},
    )
    rec_obj = json.loads(clean_receipt_p.read_text(encoding="utf-8"))
    rec_obj["effective_train_family_hashes"] = sorted(set(rec_obj["effective_train_family_hashes"]) | set(leaked_hashes))
    rec_obj["effective_train_family_hashes_digest"] = __import__("hashlib").sha256(
        json.dumps(rec_obj["effective_train_family_hashes"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    rec_obj["split_receipt_sha256"] = graft_cli.compute_split_receipt_sha256(rec_obj)
    clean_receipt_p.write_text(json.dumps(rec_obj, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overlap checkpoint's effective training pool"):
        eval_cli.evaluate_photo_box_dev_transfer(
            photo_box_dev_parquet=dev_pq,
            photo_box_parquet=train_pq,
            real_cases=real_cases,
            real_dir=cert_dir,
            real_recs=real_recs,
            ckpt_dir=ckpt_leaked_hist,
            certification_mode=True,
            scorer_fn=_scorer,
            dev_pos=4,
            dev_neg=4,
        )


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_eval_verdicts_separate_structural_provenance_and_promotion_gates() -> None:
    """Prove structural & provenance pass never imply promotion when panels are missing or fail quality gates."""
    import eval_herb_150m_ge2_graft as eval_cli

    def _make_pinned_specs(eval_cli_mod: Any) -> dict[str, dict[str, Any]]:
        import hashlib as _hl

        f1k_ids = [f"f1k_{i}" for i in range(1000)]
        rb_ids = [f"rb_{i}" for i in range(480)]
        mb_ids = [f"mb_{i}" for i in range(400)]
        aud_ids = [f"aud_{i}" for i in range(240)]
        rw_ids = [f"rw_{i}" for i in range(160)]
        return {
            "fixed1k": {
                "expected_count": 1000,
                "expected_case_ids_sha256": eval_cli_mod._case_ids_sha256(f1k_ids),
                "expected_content_identity_sha256": _hl.sha256(b"syn_f1k").hexdigest(),
            },
            "real_box_cert_v2": {
                "expected_count": 480,
                "expected_n_present": 160,
                "expected_n_absent": 320,
                "expected_case_ids_sha256": eval_cli_mod._case_ids_sha256(rb_ids),
                "expected_content_identity_sha256": _hl.sha256(b"syn_rb").hexdigest(),
            },
            "multi_image_box_cert_v2": {
                "expected_count": 400,
                "expected_n_present": 200,
                "expected_n_absent": 200,
                "expected_case_ids_sha256": eval_cli_mod._case_ids_sha256(mb_ids),
                "expected_content_identity_sha256": _hl.sha256(b"syn_mb").hexdigest(),
            },
            "audio_decision_sealed_v1": {
                "expected_count": 240,
                "expected_case_ids_sha256": eval_cli_mod._case_ids_sha256(aud_ids),
                "expected_content_identity_sha256": _hl.sha256(b"syn_aud").hexdigest(),
            },
            "realworld_multimodal_v2": {
                "expected_count": 160,
                "expected_case_ids_sha256": eval_cli_mod._case_ids_sha256(rw_ids),
                "expected_content_identity_sha256": _hl.sha256(b"syn_rw").hexdigest(),
            },
        }

    syn_specs = _make_pinned_specs(eval_cli)

    def _base_inputs() -> dict[str, Any]:
        f1k_ids = [f"f1k_{i}" for i in range(1000)]
        rb_ids = [f"rb_{i}" for i in range(480)]
        mb_ids = [f"mb_{i}" for i in range(400)]
        aud_ids = [f"aud_{i}" for i in range(240)]
        rw_ids = [f"rw_{i}" for i in range(160)]
        return {
            "inv": {"inventory_ok": True, "size_mb": 1200.0, "total_tensors": 100, "has_mm_head": True},
            "fixed1k_res": {
                "rows_total": 1000,
                "rows_checked": 1000,
                "rows_skipped": 0,
                "questions_checked": 2500,
                "questions_skipped": 0,
                "max_abs_diff_raw_logits": 0.0,
                "max_abs_diff_calibrated_logits": 0.0,
                "max_abs_diff_probs": 0.0,
                "cobatched_pure_text_max_abs_diff_probs": 0.0,
                "exact_top1_agreement": 1.0,
                "parity_pass": True,
                "cobatch_checked": True,
                "coverage_ok": True,
                "non_finite_count": 0,
                "cobatch_non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    f1k_ids,
                    expected_ids=f1k_ids,
                    panel_name="fixed1k",
                    content_identity_sha256=syn_specs["fixed1k"]["expected_content_identity_sha256"],
                    pinned_spec=syn_specs["fixed1k"],
                ),
            },
            "real_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 160, "n_absent": 320, "acc50": 0.90, "point_acc": 0.93, "miou": 0.72},
                "auroc": 0.985,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rb_ids,
                    expected_ids=rb_ids,
                    panel_name="real_box_cert_v2",
                    content_identity_sha256=syn_specs["real_box_cert_v2"]["expected_content_identity_sha256"],
                    pinned_spec=syn_specs["real_box_cert_v2"],
                ),
            },
            "photo_dev_xfer": {
                "cert_valid": True,
                "diagnostic_only_unverified_split": False,
                "fit_aborted_incomplete_calibration": False,
                "completeness_ok": True,
                "calibration_completeness": eval_cli.audit_calibration_completeness(
                    "photo_box_dev",
                    expected_selected_ids=[f"pdev_{i}" for i in range(200)],
                    expected_pos_count=120,
                    expected_neg_count=80,
                    evaluated_records=[
                        {"case_id": f"pdev_{i}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                        for i in range(200)
                    ],
                ),
                "tau_photo_dev_0fp_summary": {
                    "threshold_logit": 1.25,
                    "present_recall_iou50": 0.89,
                    "present_accept_rate": 0.91,
                    "absent_fp_count": "0/320",
                    "absent_fp_rate": 0.0,
                    "absent_fp_cp95_upper": 0.0093,
                },
            },
            "proc_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 200, "n_absent": 200, "acc50": 0.975, "point_acc": 0.98, "miou": 0.81},
                "auroc": 0.995,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    mb_ids,
                    expected_ids=mb_ids,
                    panel_name="multi_image_box_cert_v2",
                    content_identity_sha256=syn_specs["multi_image_box_cert_v2"]["expected_content_identity_sha256"],
                    pinned_spec=syn_specs["multi_image_box_cert_v2"],
                ),
            },
            "proc_xfer": {
                "fit_aborted_incomplete_calibration": False,
                "completeness_ok": True,
                "calibration_completeness": eval_cli.audit_calibration_completeness(
                    "dev_cal_v2",
                    expected_selected_ids=[f"mib_dev_cal_v2_{i:04d}" for i in range(150)],
                    expected_pos_count=120,
                    expected_neg_count=30,
                    evaluated_records=[
                        {"case_id": f"mib_dev_cal_v2_{i:04d}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                        for i in range(150)
                    ],
                ),
                "sealed_zero_leak_transfer": {
                    "tau_dev_0fp_frozen": {"gated_acc50": 0.95, "absent_fp_count": "0/200", "absent_fp_cp95_upper": 0.0149}
                },
            },
            "audio_res": {
                "n": 240,
                "correct": 216,
                "accuracy": 0.90,
                "brier": 0.05,
                "non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    aud_ids,
                    expected_ids=aud_ids,
                    panel_name="audio_decision_sealed_v1",
                    content_identity_sha256=syn_specs["audio_decision_sealed_v1"]["expected_content_identity_sha256"],
                    pinned_spec=syn_specs["audio_decision_sealed_v1"],
                ),
                "by_family": {},
            },
            "rw_res": {
                "n": 160,
                "real_acc": 0.71,
                "blank_acc": 0.50,
                "swap_acc": 0.49,
                "real_minus_blank_lift_pp": 21.0,
                "real_minus_swap_lift_pp": 22.0,
                "flip_rate": 0.45,
                "non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rw_ids,
                    expected_ids=rw_ids,
                    panel_name="realworld_multimodal_v2",
                    content_identity_sha256=syn_specs["realworld_multimodal_v2"]["expected_content_identity_sha256"],
                    pinned_spec=syn_specs["realworld_multimodal_v2"],
                ),
            },
            "pinned_manifest_specs": syn_specs,
        }

    def _to_report(verdicts: dict[str, Any], inp: dict[str, Any]) -> dict[str, Any]:
        return {
            "timestamp_utc": "2026-12-05T21:15:00Z",
            "model_label": "fixture",
            **verdicts,
            "safetensors_inventory": inp["inv"],
            "fixed1k_pure_text_invariance": inp["fixed1k_res"],
            "real_box_cert_v2": {
                **inp["real_meta"],
                "disjoint_dev_transfer": {
                    "sealed_zero_leak_transfer": {
                        "tau_dev_0fp_frozen": {"gated_acc50": 0.85, "absent_fp_count": "0/320", "absent_fp_cp95_upper": 0.0093}
                    }
                },
                **({"disjoint_photo_dev_transfer": inp["photo_dev_xfer"]} if inp["photo_dev_xfer"] is not None else {}),
            },
            "multi_image_box_cert_v2": {**inp["proc_meta"], "disjoint_dev_transfer": inp["proc_xfer"]},
            "combined_box_cert_v2": {
                "disjoint_dev_transfer": {
                    "sealed_zero_leak_transfer": {
                        "tau_dev_0fp_frozen": {"gated_acc50": 0.88, "absent_fp_count": "0/520", "absent_fp_cp95_upper": 0.0057}
                    }
                }
            },
            "audio_decision_sealed_v1": inp["audio_res"],
            "realworld_multimodal_v2": inp["rw_res"],
        }

    # Baseline all gates pass
    ok_inp = _base_inputs()
    ok_v = eval_cli.build_graft_eval_verdicts(**ok_inp)
    assert ok_v["structural_checks_pass"] is True
    assert ok_v["photo_provenance_status"] == "VERIFIED"
    assert ok_v["promotion_eligible"] is True
    assert ok_v["promotion_verdict"] == "PROMOTE_ELIGIBLE"
    assert ok_v["promotion_blockers"] == []
    assert "CERTIFIED" not in eval_cli.format_graft_eval_markdown(_to_report(ok_v, ok_inp))

    # Real non-empty EG2 asset manifest passes provenance, whereas fallback-only holds promotion
    import tempfile

    with tempfile.TemporaryDirectory() as td_eg2:
        eg2_real = Path(td_eg2) / "real"
        eg2_real.mkdir()
        (eg2_real / "preprocessor_config.json").write_text('{"size": 896}\n', encoding="utf-8")
        real_eg2_info = eval_cli.collect_eg2_processor_bundle_hashes(eg2_real)
        assert real_eg2_info["eg2_processor_provenance_kind"] == "verified_nonempty_asset_manifest"
        v_eg2_real = eval_cli.build_graft_eval_verdicts(**ok_inp, eg2_proc_info=real_eg2_info)
        assert v_eg2_real["promotion_eligible"] is True
        assert v_eg2_real["eg2_processor_provenance_kind"] == "verified_nonempty_asset_manifest"

        eg2_zero = Path(td_eg2) / "zero"
        eg2_zero.mkdir()
        (eg2_zero / "preprocessor_config.json").write_text("", encoding="utf-8")
        zero_eg2_info = eval_cli.collect_eg2_processor_bundle_hashes(eg2_zero)
        assert zero_eg2_info["eg2_processor_provenance_kind"] == "fallback_source_string_only"
        v_eg2_zero = eval_cli.build_graft_eval_verdicts(**ok_inp, eg2_proc_info=zero_eg2_info)
        assert v_eg2_zero["promotion_eligible"] is False
        assert v_eg2_zero["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
        assert "eg2_processor_fallback_only" in v_eg2_zero["promotion_blockers"]

    # Fixture 1a: structural + provenance VERIFIED, but zero Photo present recall -> HOLD_DO_NOT_PROMOTE
    bad_rec = _base_inputs()
    bad_rec["photo_dev_xfer"]["tau_photo_dev_0fp_summary"]["present_recall_iou50"] = 0.0
    v_1a = eval_cli.build_graft_eval_verdicts(**bad_rec)
    assert v_1a["structural_checks_pass"] is True
    assert v_1a["photo_provenance_status"] == "VERIFIED"
    assert v_1a["promotion_eligible"] is False
    assert v_1a["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("present_recall_iou50" in b for b in v_1a["promotion_blockers"])
    md_1a = eval_cli.format_graft_eval_markdown(_to_report(v_1a, bad_rec))
    assert "HOLD_DO_NOT_PROMOTE" in md_1a and "CERTIFIED" not in md_1a

    # Fixture 1b: structural + provenance VERIFIED, but high Photo absent FP / CP95 UB -> HOLD_DO_NOT_PROMOTE
    bad_fp = _base_inputs()
    bad_fp["photo_dev_xfer"]["tau_photo_dev_0fp_summary"]["absent_fp_count"] = "5/320"
    bad_fp["photo_dev_xfer"]["tau_photo_dev_0fp_summary"]["absent_fp_cp95_upper"] = 0.032
    v_1b = eval_cli.build_graft_eval_verdicts(**bad_fp)
    assert v_1b["structural_checks_pass"] is True
    assert v_1b["photo_provenance_status"] == "VERIFIED"
    assert v_1b["promotion_eligible"] is False
    assert v_1b["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"

    # Fixture 1c: structural + provenance VERIFIED, but VQA fails counterfactual/accuracy gate -> HOLD_DO_NOT_PROMOTE
    bad_vqa = _base_inputs()
    bad_vqa["rw_res"]["real_acc"] = 0.55
    bad_vqa["rw_res"]["real_minus_swap_lift_pp"] = -1.0
    v_1c = eval_cli.build_graft_eval_verdicts(**bad_vqa)
    assert v_1c["structural_checks_pass"] is True
    assert v_1c["photo_provenance_status"] == "VERIFIED"
    assert v_1c["promotion_eligible"] is False
    assert v_1c["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"

    # Fixture 2: structural checks pass, required Photo Box dev transfer omitted -> MISSING_OR_NOT_RUN & HOLD_DO_NOT_PROMOTE
    missing_photo = _base_inputs()
    missing_photo["photo_dev_xfer"] = None
    v_2 = eval_cli.build_graft_eval_verdicts(**missing_photo)
    assert v_2["structural_checks_pass"] is True
    assert v_2["photo_provenance_status"] == "MISSING_OR_NOT_RUN"
    assert v_2["photo_provenance_status"] != "VERIFIED"
    assert v_2["promotion_eligible"] is False
    assert v_2["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert "missing_panel:photo_box_dev_transfer" in v_2["promotion_blockers"]
    md_2 = eval_cli.format_graft_eval_markdown(_to_report(v_2, missing_photo))
    assert "HOLD_DO_NOT_PROMOTE" in md_2 and "CERTIFIED" not in md_2

    # Fixture 3: diagnostic re-carve -> DIAGNOSTIC_ONLY_UNVERIFIED_SPLIT & HOLD_DO_NOT_PROMOTE
    diag_in = _base_inputs()
    diag_in["photo_dev_xfer"]["cert_valid"] = False
    diag_in["photo_dev_xfer"]["diagnostic_only_unverified_split"] = True
    v_3 = eval_cli.build_graft_eval_verdicts(**diag_in)
    assert v_3["structural_checks_pass"] is True
    assert v_3["photo_provenance_status"] == "DIAGNOSTIC_ONLY_UNVERIFIED_SPLIT"
    assert v_3["promotion_eligible"] is False
    assert v_3["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_eval_verdicts_fail_closed_on_nan_range_ratio_and_truncated_manifests() -> None:
    """Prove NaN/Inf, out-of-bounds metrics, bad ratios, and truncated/mismatched manifests always fail closed."""
    import eval_herb_150m_ge2_graft as eval_cli

    def _clean_green() -> dict[str, Any]:
        import hashlib as _hl

        f1k_ids = [f"f1k_{i}" for i in range(1000)]
        rb_ids = [f"rb_{i}" for i in range(480)]
        mb_ids = [f"mb_{i}" for i in range(400)]
        aud_ids = [f"aud_{i}" for i in range(240)]
        rw_ids = [f"rw_{i}" for i in range(160)]
        specs = {
            "fixed1k": {
                "expected_count": 1000,
                "expected_case_ids_sha256": eval_cli._case_ids_sha256(f1k_ids),
                "expected_content_identity_sha256": _hl.sha256(b"g_f1k").hexdigest(),
            },
            "real_box_cert_v2": {
                "expected_count": 480,
                "expected_n_present": 160,
                "expected_n_absent": 320,
                "expected_case_ids_sha256": eval_cli._case_ids_sha256(rb_ids),
                "expected_content_identity_sha256": _hl.sha256(b"g_rb").hexdigest(),
            },
            "multi_image_box_cert_v2": {
                "expected_count": 400,
                "expected_n_present": 200,
                "expected_n_absent": 200,
                "expected_case_ids_sha256": eval_cli._case_ids_sha256(mb_ids),
                "expected_content_identity_sha256": _hl.sha256(b"g_mb").hexdigest(),
            },
            "audio_decision_sealed_v1": {
                "expected_count": 240,
                "expected_case_ids_sha256": eval_cli._case_ids_sha256(aud_ids),
                "expected_content_identity_sha256": _hl.sha256(b"g_aud").hexdigest(),
            },
            "realworld_multimodal_v2": {
                "expected_count": 160,
                "expected_case_ids_sha256": eval_cli._case_ids_sha256(rw_ids),
                "expected_content_identity_sha256": _hl.sha256(b"g_rw").hexdigest(),
            },
        }
        return {
            "inv": {"inventory_ok": True, "size_mb": 1200.0, "total_tensors": 100, "has_mm_head": True},
            "fixed1k_res": {
                "rows_total": 1000,
                "rows_checked": 1000,
                "rows_skipped": 0,
                "questions_checked": 2500,
                "questions_skipped": 0,
                "max_abs_diff_raw_logits": 0.0,
                "max_abs_diff_calibrated_logits": 0.0,
                "max_abs_diff_probs": 0.0,
                "cobatched_pure_text_max_abs_diff_probs": 0.0,
                "exact_top1_agreement": 1.0,
                "parity_pass": True,
                "cobatch_checked": True,
                "coverage_ok": True,
                "non_finite_count": 0,
                "cobatch_non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    f1k_ids,
                    expected_ids=f1k_ids,
                    panel_name="fixed1k",
                    content_identity_sha256=specs["fixed1k"]["expected_content_identity_sha256"],
                    pinned_spec=specs["fixed1k"],
                ),
            },
            "real_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 160, "n_absent": 320, "acc50": 0.90, "point_acc": 0.93, "miou": 0.72},
                "auroc": 0.985,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rb_ids,
                    expected_ids=rb_ids,
                    panel_name="real_box_cert_v2",
                    content_identity_sha256=specs["real_box_cert_v2"]["expected_content_identity_sha256"],
                    pinned_spec=specs["real_box_cert_v2"],
                ),
            },
            "photo_dev_xfer": {
                "cert_valid": True,
                "diagnostic_only_unverified_split": False,
                "fit_aborted_incomplete_calibration": False,
                "completeness_ok": True,
                "calibration_completeness": eval_cli.audit_calibration_completeness(
                    "photo_box_dev",
                    expected_selected_ids=[f"pdev_{i}" for i in range(200)],
                    expected_pos_count=120,
                    expected_neg_count=80,
                    evaluated_records=[
                        {"case_id": f"pdev_{i}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                        for i in range(200)
                    ],
                ),
                "tau_photo_dev_0fp_summary": {
                    "threshold_logit": 1.25,
                    "present_recall_iou50": 0.89,
                    "present_accept_rate": 0.91,
                    "absent_fp_count": "0/320",
                    "absent_fp_rate": 0.0,
                    "absent_fp_cp95_upper": 0.0093,
                },
            },
            "proc_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 200, "n_absent": 200, "acc50": 0.975, "point_acc": 0.98, "miou": 0.81},
                "auroc": 0.995,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    mb_ids,
                    expected_ids=mb_ids,
                    panel_name="multi_image_box_cert_v2",
                    content_identity_sha256=specs["multi_image_box_cert_v2"]["expected_content_identity_sha256"],
                    pinned_spec=specs["multi_image_box_cert_v2"],
                ),
            },
            "proc_xfer": {
                "fit_aborted_incomplete_calibration": False,
                "completeness_ok": True,
                "calibration_completeness": eval_cli.audit_calibration_completeness(
                    "dev_cal_v2",
                    expected_selected_ids=[f"mib_dev_cal_v2_{i:04d}" for i in range(150)],
                    expected_pos_count=120,
                    expected_neg_count=30,
                    evaluated_records=[
                        {"case_id": f"mib_dev_cal_v2_{i:04d}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                        for i in range(150)
                    ],
                ),
                "sealed_zero_leak_transfer": {
                    "tau_dev_0fp_frozen": {"gated_acc50": 0.95, "absent_fp_count": "0/200", "absent_fp_cp95_upper": 0.0149}
                },
            },
            "audio_res": {
                "n": 240,
                "correct": 216,
                "accuracy": 0.90,
                "brier": 0.05,
                "non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    aud_ids,
                    expected_ids=aud_ids,
                    panel_name="audio_decision_sealed_v1",
                    content_identity_sha256=specs["audio_decision_sealed_v1"]["expected_content_identity_sha256"],
                    pinned_spec=specs["audio_decision_sealed_v1"],
                ),
                "by_family": {},
            },
            "rw_res": {
                "n": 160,
                "real_acc": 0.71,
                "blank_acc": 0.50,
                "swap_acc": 0.49,
                "real_minus_blank_lift_pp": 21.0,
                "real_minus_swap_lift_pp": 22.0,
                "flip_rate": 0.45,
                "non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rw_ids,
                    expected_ids=rw_ids,
                    panel_name="realworld_multimodal_v2",
                    content_identity_sha256=specs["realworld_multimodal_v2"]["expected_content_identity_sha256"],
                    pinned_spec=specs["realworld_multimodal_v2"],
                ),
            },
            "pinned_manifest_specs": specs,
        }

    # Baseline sanity
    base_v = eval_cli.build_graft_eval_verdicts(**_clean_green())
    assert base_v["promotion_eligible"] is True and base_v["promotion_verdict"] == "PROMOTE_ELIGIBLE"

    # Fixture 1a: NaN in RW-V2 lifts (otherwise completely green) MUST fail closed!
    nan_rw = _clean_green()
    nan_rw["rw_res"]["real_minus_blank_lift_pp"] = float("nan")
    nan_rw["rw_res"]["real_minus_swap_lift_pp"] = float("inf")
    v_nan_rw = eval_cli.build_graft_eval_verdicts(**nan_rw)
    assert v_nan_rw["promotion_eligible"] is False
    assert v_nan_rw["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("nonfinite_or_out_of_range:realworld_multimodal_v2.real_minus_blank_lift_pp" in b for b in v_nan_rw["promotion_blockers"])
    assert any("nonfinite_or_out_of_range:realworld_multimodal_v2.real_minus_swap_lift_pp" in b for b in v_nan_rw["promotion_blockers"])

    # Fixture 1b: NaN across Real Box acc50, MIB acc50, Audio acc, and Photo threshold/ratio bounds
    for mut_fn, expect_substr in (
        (lambda d: d["real_meta"]["raw_metrics"].__setitem__("acc50", float("nan")), "real_box_cert_v2.raw_acc50"),
        (lambda d: d["proc_meta"]["raw_metrics"].__setitem__("acc50", float("nan")), "multi_image_box_cert_v2.raw_acc50"),
        (lambda d: d["audio_res"].__setitem__("accuracy", float("nan")), "audio_decision_sealed_v1.accuracy"),
        (lambda d: d["rw_res"].__setitem__("real_acc", 1.25), "realworld_multimodal_v2.real_acc"),
        (lambda d: d["photo_dev_xfer"]["tau_photo_dev_0fp_summary"].__setitem__("threshold_logit", float("nan")), "photo_box.threshold_logit"),
        (lambda d: d["photo_dev_xfer"]["tau_photo_dev_0fp_summary"].__setitem__("absent_fp_count", "330/320"), "invalid_ratio_pair:photo_box.absent_fp_count"),
    ):
        cand = _clean_green()
        mut_fn(cand)
        vv = eval_cli.build_graft_eval_verdicts(**cand)
        assert vv["promotion_eligible"] is False and vv["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
        assert any(expect_substr in b for b in vv["promotion_blockers"]), f"Expected {expect_substr} in {vv['promotion_blockers']}"

    # Fixture 2a: Truncated panel evaluation (479/480 cases evaluated vs 480 manifest) -> HOLD_DO_NOT_PROMOTE
    trunc_eval = _clean_green()
    exp_rb = [f"rb_{i}" for i in range(480)]
    trunc_eval["real_meta"]["manifest_coverage"] = eval_cli.audit_panel_manifest_coverage(
        exp_rb[:-1], expected_ids=exp_rb, panel_name="real_box_cert_v2"
    )
    v_tr_eval = eval_cli.build_graft_eval_verdicts(**trunc_eval)
    assert v_tr_eval["promotion_eligible"] is False
    assert v_tr_eval["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("coverage_truncated:real_box_cert_v2" in b for b in v_tr_eval["promotion_blockers"])

    # Fixture 2b: Truncated manifest file on disk (e.g. 120/120 audio rows < pinned 240) -> HOLD_DO_NOT_PROMOTE
    trunc_manifest = _clean_green()
    short_aud = [f"aud_{i}" for i in range(120)]
    trunc_manifest["audio_res"]["n"] = 120
    trunc_manifest["audio_res"]["correct"] = 120
    trunc_manifest["audio_res"]["accuracy"] = 1.0
    trunc_manifest["audio_res"]["manifest_coverage"] = eval_cli.audit_panel_manifest_coverage(
        short_aud, expected_ids=short_aud, panel_name="audio_decision_sealed_v1"
    )
    v_tr_man = eval_cli.build_graft_eval_verdicts(**trunc_manifest)
    assert v_tr_man["promotion_eligible"] is False
    assert v_tr_man["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("coverage_pinned_count_mismatch:audio_decision_sealed_v1" in b for b in v_tr_man["promotion_blockers"])

    # Fixture 2c: Evaluated case-ID digest mismatch (wrong case IDs vs pinned manifest) -> HOLD_DO_NOT_PROMOTE
    bad_ids = _clean_green()
    exp_rw = [f"rw_{i}" for i in range(160)]
    wrong_rw = [f"wrong_{i}" for i in range(160)]
    bad_ids["rw_res"]["manifest_coverage"] = eval_cli.audit_panel_manifest_coverage(
        wrong_rw, expected_ids=exp_rw, panel_name="realworld_multimodal_v2"
    )
    v_bad_ids = eval_cli.build_graft_eval_verdicts(**bad_ids)
    assert v_bad_ids["promotion_eligible"] is False
    assert v_bad_ids["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("coverage_digest_mismatch:realworld_multimodal_v2" in b for b in v_bad_ids["promotion_blockers"])

    # Fixture 2d: Pinned manifest SHA-256 mismatch caught even if local expected_ids was tampered to match wrong_rw
    tampered_local = _clean_green()
    tampered_local["rw_res"]["manifest_coverage"] = eval_cli.audit_panel_manifest_coverage(
        wrong_rw,
        expected_ids=wrong_rw,
        panel_name="realworld_multimodal_v2",
        content_identity_sha256=tampered_local["pinned_manifest_specs"]["realworld_multimodal_v2"]["expected_content_identity_sha256"],
        pinned_spec=tampered_local["pinned_manifest_specs"]["realworld_multimodal_v2"],
    )
    v_pinned_sha = eval_cli.build_graft_eval_verdicts(**tampered_local)
    assert v_pinned_sha["promotion_eligible"] is False
    assert v_pinned_sha["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("counterfeit_or_unpinned_manifest:realworld_multimodal_v2:case_ids_sha256_mismatch" in b for b in v_pinned_sha["promotion_blockers"])


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_counterfeit_same_size_substitution_fails_closed_against_immutable_pinned_digests(tmp_path: Path) -> None:
    """Prove same-size manifest substitution (IDs, gold labels, or media bytes) fails closed against immutable specs."""
    import hashlib as _hl
    import eval_herb_150m_ge2_graft as eval_cli

    # 1. Verify committed immutable production specs in configs/ pin all 5 panels with full 64-hex digests
    for p_name in (
        "fixed1k",
        "real_box_cert_v2",
        "multi_image_box_cert_v2",
        "audio_decision_sealed_v1",
        "realworld_multimodal_v2",
    ):
        sp = eval_cli.DEFAULT_PINNED_PANEL_MANIFEST_SPECS[p_name]
        assert len(str(sp.get("expected_case_ids_sha256") or "")) == 64
        assert len(str(sp.get("expected_content_identity_sha256") or "")) == 64
        assert len(str(sp.get("expected_manifest_file_sha256") or "")) == 64

    # 2. Same-size counterfeit manifests (exact 1000/480/400/240/160 counts matching runtime IDs locally)
    # against production DEFAULT_PINNED_PANEL_MANIFEST_SPECS MUST be marked coverage_against_supplied_manifest_only
    # and HOLD_DO_NOT_PROMOTE!
    f1k_ids = [f"fake_f1k_{i}" for i in range(1000)]
    rb_ids = [f"fake_rb_{i}" for i in range(480)]
    mb_ids = [f"fake_mb_{i}" for i in range(400)]
    aud_ids = [f"fake_aud_{i}" for i in range(240)]
    rw_ids = [f"fake_rw_{i}" for i in range(160)]
    rw_cov_fake = eval_cli.audit_panel_manifest_coverage(
        rw_ids,
        expected_ids=rw_ids,
        panel_name="realworld_multimodal_v2",
        content_identity_sha256=_hl.sha256(b"counterfeit_content").hexdigest(),
    )
    assert rw_cov_fake["coverage_complete"] is True
    assert rw_cov_fake["pinned_identity_verified"] is False
    assert rw_cov_fake["coverage_scope"] == "coverage_against_supplied_manifest_only"

    # 2a. When fixed1k IS genuine, counterfeit same-size multimodal panels keep structural_checks_pass=True
    #     and photo_provenance_status="VERIFIED", yet force HOLD_DO_NOT_PROMOTE!
    f1k_sp = eval_cli.DEFAULT_PINNED_PANEL_MANIFEST_SPECS["fixed1k"]
    genuine_f1k_cov = {
        "panel_name": "fixed1k",
        "manifest_path": None,
        "manifest_file_sha256": f1k_sp["expected_manifest_file_sha256"],
        "content_identity_sha256": f1k_sp["expected_content_identity_sha256"],
        "expected_count": 1000,
        "evaluated_count": 1000,
        "unique_evaluated_count": 1000,
        "duplicate_count": 0,
        "missing_count": 0,
        "extra_count": 0,
        "expected_case_ids_sha256": f1k_sp["expected_case_ids_sha256"],
        "evaluated_case_ids_sha256": f1k_sp["expected_case_ids_sha256"],
        "coverage_complete": True,
        "pinned_identity_verified": True,
        "coverage_scope": "pinned_immutable_manifest_verified",
        "media_integrity_errors": [],
    }
    base_fake_kwargs = dict(
        inv={"inventory_ok": True, "size_mb": 1200.0, "total_tensors": 100, "has_mm_head": True},
        fixed1k_res={
            "rows_total": 1000,
            "rows_checked": 1000,
            "rows_skipped": 0,
            "questions_checked": 2500,
            "questions_skipped": 0,
            "max_abs_diff_raw_logits": 0.0,
            "max_abs_diff_calibrated_logits": 0.0,
            "max_abs_diff_probs": 0.0,
            "cobatched_pure_text_max_abs_diff_probs": 0.0,
            "exact_top1_agreement": 1.0,
            "parity_pass": True,
            "cobatch_checked": True,
            "coverage_ok": True,
            "non_finite_count": 0,
            "cobatch_non_finite_count": 0,
            "manifest_coverage": genuine_f1k_cov,
        },
        real_meta={
            "errors": 0,
            "non_finite_count": 0,
            "raw_metrics": {"n_present": 160, "n_absent": 320, "acc50": 0.90, "point_acc": 0.93, "miou": 0.72},
            "auroc": 0.985,
            "manifest_coverage": eval_cli.audit_panel_manifest_coverage(rb_ids, expected_ids=rb_ids, panel_name="real_box_cert_v2"),
        },
        photo_dev_xfer={
            "cert_valid": True,
            "diagnostic_only_unverified_split": False,
            "fit_aborted_incomplete_calibration": False,
            "completeness_ok": True,
            "calibration_completeness": eval_cli.audit_calibration_completeness(
                "photo_box_dev",
                expected_selected_ids=[f"pdev_{i}" for i in range(200)],
                expected_pos_count=120,
                expected_neg_count=80,
                evaluated_records=[
                    {"case_id": f"pdev_{i}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                    for i in range(200)
                ],
            ),
            "tau_photo_dev_0fp_summary": {
                "threshold_logit": 1.25,
                "present_recall_iou50": 0.89,
                "present_accept_rate": 0.91,
                "absent_fp_count": "0/320",
                "absent_fp_rate": 0.0,
                "absent_fp_cp95_upper": 0.0093,
            },
        },
        proc_meta={
            "errors": 0,
            "non_finite_count": 0,
            "raw_metrics": {"n_present": 200, "n_absent": 200, "acc50": 0.975, "point_acc": 0.98, "miou": 0.81},
            "auroc": 0.995,
            "manifest_coverage": eval_cli.audit_panel_manifest_coverage(mb_ids, expected_ids=mb_ids, panel_name="multi_image_box_cert_v2"),
        },
        proc_xfer={
            "fit_aborted_incomplete_calibration": False,
            "completeness_ok": True,
            "calibration_completeness": eval_cli.audit_calibration_completeness(
                "dev_cal_v2",
                expected_selected_ids=[f"mib_dev_cal_v2_{i:04d}" for i in range(150)],
                expected_pos_count=120,
                expected_neg_count=30,
                evaluated_records=[
                    {"case_id": f"mib_dev_cal_v2_{i:04d}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
                    for i in range(150)
                ],
            ),
            "sealed_zero_leak_transfer": {
                "tau_dev_0fp_frozen": {"gated_acc50": 0.95, "absent_fp_count": "0/200", "absent_fp_cp95_upper": 0.0149}
            },
        },
        audio_res={
            "n": 240,
            "correct": 216,
            "accuracy": 0.90,
            "brier": 0.05,
            "non_finite_count": 0,
            "manifest_coverage": eval_cli.audit_panel_manifest_coverage(aud_ids, expected_ids=aud_ids, panel_name="audio_decision_sealed_v1"),
        },
        rw_res={
            "n": 160,
            "real_acc": 0.71,
            "blank_acc": 0.50,
            "swap_acc": 0.49,
            "real_minus_blank_lift_pp": 21.0,
            "real_minus_swap_lift_pp": 22.0,
            "flip_rate": 0.45,
            "non_finite_count": 0,
            "manifest_coverage": rw_cov_fake,
        },
    )
    counterfeit_mm_v = eval_cli.build_graft_eval_verdicts(**base_fake_kwargs)
    assert counterfeit_mm_v["structural_checks_pass"] is True
    assert counterfeit_mm_v["photo_provenance_status"] == "VERIFIED"
    assert counterfeit_mm_v["promotion_eligible"] is False
    assert counterfeit_mm_v["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("counterfeit_or_unpinned_manifest:" in b for b in counterfeit_mm_v["promotion_blockers"])

    # 2b. Substituting same-size counterfeit fixed1k ALSO fails structural_checks_pass!
    fake_f1k_kwargs = dict(base_fake_kwargs)
    fake_f1k_kwargs["fixed1k_res"] = {
        **base_fake_kwargs["fixed1k_res"],
        "manifest_coverage": eval_cli.audit_panel_manifest_coverage(f1k_ids, expected_ids=f1k_ids, panel_name="fixed1k"),
    }
    counterfeit_f1k_v = eval_cli.build_graft_eval_verdicts(**fake_f1k_kwargs)
    assert counterfeit_f1k_v["structural_checks_pass"] is False
    assert counterfeit_f1k_v["promotion_eligible"] is False
    assert counterfeit_f1k_v["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("counterfeit_or_unpinned_manifest:fixed1k:" in b for b in counterfeit_f1k_v["promotion_blockers"])

    # 3. Same-ID & same-count counterfeit gold-label substitution + on-disk media-byte substitution
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    canon_rows = []
    for i in range(160):
        img_p = img_dir / f"rw_{i}.png"
        img_bytes = f"REAL_IMAGE_{i}".encode()
        img_p.write_bytes(img_bytes)
        canon_rows.append(
            {
                "item_id": f"rw_{i}",
                "benchmark": "rwv2",
                "subtask": "chart",
                "kind": "choice",
                "state": f"img_{i}",
                "question": "Q?",
                "options": {"A": "1", "B": "2"},
                "option_keys": ["A", "B"],
                "gold_label": "A",
                "image_rel": f"images/rw_{i}.png",
                "image_raw_sha256": _hl.sha256(img_bytes).hexdigest(),
            }
        )
    canon_content_sha, canon_errs = eval_cli.compute_panel_content_identity_sha256(
        "realworld_multimodal_v2", canon_rows, base_dir=tmp_path
    )
    assert canon_errs == []
    pinned_rw_spec = {
        "expected_count": 160,
        "expected_case_ids_sha256": eval_cli._case_ids_sha256(rw_ids),
        "expected_content_identity_sha256": canon_content_sha,
    }
    ok_rw_cov = eval_cli.audit_panel_manifest_coverage(
        rw_ids, expected_ids=rw_ids, panel_name="realworld_multimodal_v2", content_identity_sha256=canon_content_sha, pinned_spec=pinned_rw_spec
    )
    assert ok_rw_cov["pinned_identity_verified"] is True and ok_rw_cov["coverage_scope"] == "pinned_immutable_manifest_verified"

    # 3a. Flip gold_label while keeping identical item_ids and identical 160 count -> content_identity_sha256 rejects!
    flipped_gold_rows = [dict(r) for r in canon_rows]
    flipped_gold_rows[0]["gold_label"] = "B"
    flip_sha, flip_errs = eval_cli.compute_panel_content_identity_sha256(
        "realworld_multimodal_v2", flipped_gold_rows, base_dir=tmp_path
    )
    assert flip_errs == [] and flip_sha != canon_content_sha
    flip_cov = eval_cli.audit_panel_manifest_coverage(
        rw_ids, expected_ids=rw_ids, panel_name="realworld_multimodal_v2", content_identity_sha256=flip_sha, pinned_spec=pinned_rw_spec
    )
    assert flip_cov["pinned_identity_verified"] is False
    assert flip_cov["coverage_scope"] == "coverage_against_supplied_manifest_only"
    assert eval_cli._check_panel_manifest_coverage({"manifest_coverage": flip_cov}, "realworld_multimodal_v2", spec=pinned_rw_spec, reported_n=160)

    # 3b. Swap media file bytes on disk while keeping identical manifest rows/IDs/gold -> media mismatch rejects!
    (img_dir / "rw_0.png").write_bytes(b"TAMPERED_IMAGE_0")
    disk_sha, disk_errs = eval_cli.compute_panel_content_identity_sha256(
        "realworld_multimodal_v2", canon_rows, base_dir=tmp_path
    )
    assert disk_errs and "image_media_sha256_mismatch" in disk_errs[0]
    disk_cov = eval_cli.audit_panel_manifest_coverage(
        rw_ids,
        expected_ids=rw_ids,
        panel_name="realworld_multimodal_v2",
        content_identity_sha256=disk_sha,
        pinned_spec=pinned_rw_spec,
        media_integrity_errors=disk_errs,
    )
    assert disk_cov["pinned_identity_verified"] is False
    assert disk_cov["coverage_scope"] == "counterfeit_on_disk_media_mismatch"
    assert eval_cli._check_panel_manifest_coverage({"manifest_coverage": disk_cov}, "realworld_multimodal_v2", spec=pinned_rw_spec, reported_n=160)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_audio_scorer_distinguishes_intentional_audio_only_vs_missing_declared_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Contrast intentional audio-only rows (valid) vs missing declared image rows (fail closed, no audio-only fallback)."""
    import hashlib as _hl
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import eval_herb_150m_ge2_graft as eval_cli

    graft, _, _ = _build_tiny_graft(seed=955)

    class _Tok:
        def __call__(
            self,
            text: str,
            return_offsets_mapping: bool = True,
            truncation: bool = True,
            max_length: int = 1536,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            toks = [((ord(ch) % 90) + 10) for ch in text[: int(max_length)]]
            offs = [(i, i + 1) for i in range(len(toks))]
            return {"input_ids": torch.tensor([toks], dtype=torch.long), "offset_mapping": torch.tensor([offs], dtype=torch.long)}

    class _FeatExt:
        def __call__(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {"input_features": torch.randn(1, 16, 16), "input_features_mask": torch.ones((1, 16), dtype=torch.bool)}

    class _ImgProc:
        def __call__(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {"pixel_values": torch.randn(1, 36, 12), "image_position_ids": _make_grid_pos(6, 6).unsqueeze(0)}

    proc = type("Proc", (), {"feature_extractor": _FeatExt(), "image_processor": _ImgProc()})()
    tok = _Tok()

    # Case A: Intentional audio-only item (image_path=None) with real WAV file
    dir_a = tmp_path / "audio_only"
    (dir_a / "wavs").mkdir(parents=True)
    wav_a = dir_a / "wavs" / "a0.wav"
    sf.write(str(wav_a), np.zeros(1600, dtype=np.float32), 16000)
    wav_a_sha = _hl.sha256(wav_a.read_bytes()).hexdigest()
    row_a = {
        "id": "aud_only_0",
        "family": "temporal_order",
        "task_type": "choice",
        "question": "How many?",
        "options_json": json.dumps({"1": "1", "2": "2"}),
        "gold_key": "1",
        "gold_idx": 0,
        "audio_path": "wavs/a0.wav",
        "image_path": None,
        "audio_sha256": wav_a_sha,
    }
    pq_a = dir_a / "eval_sealed.parquet"
    pq.write_table(pa.Table.from_pylist([row_a]), str(pq_a))

    res_a = eval_cli.score_audio_sealed_graft(graft, tok, proc, dir_a, device=torch.device("cpu"))
    assert res_a["missing_declared_media_count"] == 0
    assert res_a["coverage_ok"] is True
    assert res_a["manifest_coverage"]["coverage_complete"] is True
    assert res_a["manifest_coverage"]["evaluated_count"] == 1

    exp_sha_a, errs_a = eval_cli.compute_panel_content_identity_sha256("audio_decision_sealed_v1", [row_a], base_dir=dir_a)
    assert errs_a == []
    assert res_a["manifest_coverage"]["content_identity_sha256"] == exp_sha_a

    # Replacing WAV bytes on disk changes processed content digest even if Parquet `audio_sha256` wasn't edited
    sf.write(str(wav_a), np.ones(1600, dtype=np.float32) * 0.25, 16000)
    res_a_tampered = eval_cli.score_audio_sealed_graft(graft, tok, proc, dir_a, device=torch.device("cpu"))
    assert res_a_tampered["manifest_coverage"]["content_identity_sha256"] != exp_sha_a
    assert res_a_tampered["manifest_coverage"]["media_integrity_errors"]
    assert res_a_tampered["manifest_coverage"]["coverage_scope"] == "counterfeit_on_disk_media_mismatch"

    # Case B: Item declaring image (`image_path` pointing to missing file on disk, even with audio present & `image_raw_sha256` supplied!)
    dir_b = tmp_path / "missing_img"
    (dir_b / "wavs").mkdir(parents=True)
    wav_b = dir_b / "wavs" / "b0.wav"
    sf.write(str(wav_b), np.zeros(1600, dtype=np.float32), 16000)
    wav_b_sha = _hl.sha256(wav_b.read_bytes()).hexdigest()
    fake_raw_img_sha = _hl.sha256(b"absent_declared_image_bytes").hexdigest()
    row_b = {
        "id": "aud_vis_0",
        "family": "av_sync",
        "task_type": "choice",
        "question": "Match?",
        "options_json": json.dumps({"yes": "Yes", "no": "No"}),
        "gold_key": "yes",
        "gold_idx": 0,
        "audio_path": "wavs/b0.wav",
        "image_path": "images/missing_frame.png",
        "audio_sha256": wav_b_sha,
        "image_raw_sha256": fake_raw_img_sha,
    }
    pq_b = dir_b / "eval_sealed.parquet"
    pq.write_table(pa.Table.from_pylist([row_b]), str(pq_b))

    fd_calls = 0
    orig_fd = graft.forward_decisions

    def _counting_fd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal fd_calls
        fd_calls += 1
        return orig_fd(*args, **kwargs)

    monkeypatch.setattr(graft, "forward_decisions", _counting_fd)
    res_b = eval_cli.score_audio_sealed_graft(graft, tok, proc, dir_b, device=torch.device("cpu"))
    # Must NOT fall back to audio-only!
    assert fd_calls == 0
    assert res_b["missing_declared_media_count"] == 1
    assert res_b["coverage_ok"] is False
    assert res_b["manifest_coverage"]["coverage_complete"] is False
    assert res_b["manifest_coverage"]["evaluated_count"] == 0
    assert res_b["manifest_coverage"]["coverage_scope"] == "missing_declared_media"
    assert res_b["manifest_coverage"]["media_integrity_errors"]
    # Digest must NEVER match a digest computed with the absent declared image hash!
    sha_with_fake_raw, _ = eval_cli.compute_panel_content_identity_sha256(
        "audio_decision_sealed_v1", [row_b], base_dir=dir_b, require_on_disk_media=False
    )
    assert res_b["manifest_coverage"]["content_identity_sha256"] != sha_with_fake_raw

    spec_b = {
        "expected_count": 1,
        "expected_case_ids_sha256": eval_cli._case_ids_sha256(["aud_vis_0"]),
        "expected_content_identity_sha256": sha_with_fake_raw,
    }
    issues = eval_cli._check_panel_manifest_coverage(res_b, "audio_decision_sealed_v1", spec=spec_b, reported_n=1)
    assert any("missing_declared_media:audio_decision_sealed_v1:count=1" in it for it in issues)

    v_b = eval_cli.build_graft_eval_verdicts(
        inv={"inventory_ok": True},
        fixed1k_res={"parity_pass": True, "cobatch_checked": True, "coverage_ok": True, "non_finite_count": 0},
        real_meta=None,
        photo_dev_xfer=None,
        proc_meta=None,
        proc_xfer=None,
        audio_res=res_b,
        rw_res=None,
        pinned_manifest_specs={"audio_decision_sealed_v1": spec_b},
    )
    assert v_b["promotion_eligible"] is False
    assert v_b["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("missing_declared_media:audio_decision_sealed_v1" in b for b in v_b["promotion_blockers"])


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_calibration_completeness_aborts_before_fitting_on_undecodable_dropped_absent_and_short_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove undecodable Photo rows, dropped absent Photo rows, and short synthetic dev panels abort BEFORE fitting."""
    import io
    import random
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    import eval_herb_150m_ge2_graft as eval_cli
    import train_herb_150m_ge2_graft as graft_cli

    def _png_bytes(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, format="PNG")
        return buf.getvalue()

    # Build a Photo dev table with 10 pos + 10 neg embedded-byte rows (unique per-row PNGs so train vs dev SHA-256s are disjoint),
    # plus seed=20261219 selecting 8 pos + 8 neg. Corrupt the FIRST selected row's second image byte buffer so it is
    # undecodable; the remaining unused rows MUST NOT backfill it!
    seed_val = 20261219
    all_rows = []
    for i in range(20):
        pres = i < 10
        all_rows.append(
            {
                "id": f"pdev_{i}",
                "coco_image_id": f"pcoco_{i}",
                "present": pres,
                "gt_box": [0.1, 0.1, 0.5, 0.5] if pres else None,
                "image_bytes_list": [_png_bytes((10 + i, 20, 30)), _png_bytes((40 + i, 50, 60))],
                "state": "<image> <image>",
                "question": "Locate target.",
            }
        )

    # Identify deterministically the first row that RNG(seed=20261219) selects
    rng = random.Random(seed_val)
    idxs = list(range(len(all_rows)))
    rng.shuffle(idxs)
    first_selected_idx = idxs[0]
    undecodable_id = all_rows[first_selected_idx]["id"]

    rows_fix1 = [dict(r) for r in all_rows]
    rows_fix1[first_selected_idx]["image_bytes_list"] = [_png_bytes((10 + first_selected_idx, 20, 30)), b"NOT_A_VALID_PNG_HEADER"]

    train_rows = [
        {
            "id": f"ptr_{i}",
            "coco_image_id": f"ptrcoco_{i}",
            "present": i < 4,
            "gt_box": [0.2, 0.2, 0.4, 0.4] if i < 4 else None,
            "image_bytes_list": [_png_bytes((200 + i, 10, 20)), _png_bytes((220 + i, 30, 40))],
        }
        for i in range(8)
    ]
    train_pq = tmp_path / "photo_train.parquet"
    fix1_pq = tmp_path / "photo_dev_fix1.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), str(train_pq))
    pq.write_table(pa.Table.from_pylist(rows_fix1), str(fix1_pq))

    real_dir = tmp_path / "real_box_cert_v2"
    real_dir.mkdir()
    real_cases = []
    real_recs = []
    for i in range(10):
        pres = i < 5
        sc = real_dir / f"r_sc_{i}.bin"
        ex = real_dir / f"r_ex_{i}.bin"
        sc.write_bytes(f"R_SC_{i}".encode())
        ex.write_bytes(f"R_EX_{i}".encode())
        real_cases.append({"case_id": f"rc_{i}", "coco_image_id": f"rcoco_{i}", "scene_path": str(sc), "exemplar_path": str(ex), "present": pres})
        real_recs.append(
            {
                "case_id": f"rc_{i}",
                "present": pres,
                "difficulty": "easy" if pres else "absent",
                "iou": 0.8 if pres else 0.0,
                "point_in": pres,
                "conf_logit": 2.0 if pres else 0.1,
                "confidence": 0.88 if pres else 0.52,
                "mask_max": 0.9 if pres else 0.1,
                "mask_mean": 0.5 if pres else 0.05,
            }
        )

    graft, _, _ = _build_tiny_graft(seed=961)
    ckpt_dir = graft.save_pretrained(tmp_path / "ckpt_cal_complete")
    graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=ckpt_dir,
        train_rows=train_rows,
        dev_rows=rows_fix1,
        train_parquet_paths=[train_pq],
        dev_parquet=fix1_pq,
        split_audit={"disjoint_ok": True},
    )

    fit_calls = 0
    orig_fit = eval_cli.fit_dev_and_transfer_to_sealed

    def _counting_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(eval_cli, "fit_dev_and_transfer_to_sealed", _counting_fit)

    def _ok_scorer(cases: list[dict[str, Any]], _bdir: Path) -> list[dict[str, Any]]:
        return [
            {
                "case_id": c["case_id"],
                "present": bool(c["present"]),
                "difficulty": "photo_dev",
                "iou": 0.85 if c["present"] else 0.0,
                "point_in": bool(c["present"]),
                "conf_logit": 2.5 if c["present"] else 0.5,
                "confidence": 0.92 if c["present"] else 0.62,
            }
            for c in cases
        ]

    # Fixture 1: undecodable selected Photo Box row -> must NOT backfill from extra rows, must stop BEFORE fitting!
    xfer_fix1 = eval_cli.evaluate_photo_box_dev_transfer(
        photo_box_dev_parquet=fix1_pq,
        photo_box_parquet=train_pq,
        real_cases=real_cases,
        real_dir=real_dir,
        real_recs=real_recs,
        ckpt_dir=ckpt_dir,
        certification_mode=True,
        scorer_fn=_ok_scorer,
        dev_pos=8,
        dev_neg=8,
        seed=seed_val,
    )
    assert fit_calls == 0
    assert xfer_fix1 is not None
    assert xfer_fix1["fit_aborted_incomplete_calibration"] is True
    assert xfer_fix1["completeness_ok"] is False
    assert xfer_fix1["tau_photo_dev_0fp_summary"]["threshold_logit"] is None
    comp1 = xfer_fix1["calibration_completeness"]
    assert comp1["completeness_ok"] is False
    assert comp1["undecodable_count"] == 1
    assert comp1["undecodable_ids"] == [undecodable_id]
    assert comp1["missing_ids"] == [undecodable_id]
    assert comp1["expected_pos_count"] == 8 and comp1["expected_neg_count"] == 8

    # Fixture 2: healthy rows selected, but highest-scoring absent Photo Box row is dropped by scorer/decoding -> stops BEFORE fitting!
    fix2_pq = tmp_path / "photo_dev_fix2.parquet"
    pq.write_table(pa.Table.from_pylist(all_rows), str(fix2_pq))
    graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=ckpt_dir,
        train_rows=train_rows,
        dev_rows=all_rows,
        train_parquet_paths=[train_pq],
        dev_parquet=fix2_pq,
        split_audit={"disjoint_ok": True},
    )

    dropped_absent_id: str | None = None

    def _drop_highest_absent_scorer(cases: list[dict[str, Any]], _bdir: Path) -> list[dict[str, Any]]:
        nonlocal dropped_absent_id
        absent_cases = [c for c in cases if not bool(c["present"])]
        assert absent_cases
        dropped_absent_id = str(absent_cases[0]["case_id"])
        out = []
        for c in cases:
            if str(c["case_id"]) == dropped_absent_id:
                continue  # Simulates dropping the highest-scoring absent row (conf_logit=5.0) before fit
            pres = bool(c["present"])
            out.append(
                {
                    "case_id": c["case_id"],
                    "present": pres,
                    "difficulty": "photo_dev",
                    "iou": 0.9 if pres else 0.0,
                    "point_in": pres,
                    "conf_logit": 3.0 if pres else 0.2,
                    "confidence": 0.95 if pres else 0.55,
                }
            )
        return out

    xfer_fix2 = eval_cli.evaluate_photo_box_dev_transfer(
        photo_box_dev_parquet=fix2_pq,
        photo_box_parquet=train_pq,
        real_cases=real_cases,
        real_dir=real_dir,
        real_recs=real_recs,
        ckpt_dir=ckpt_dir,
        certification_mode=True,
        scorer_fn=_drop_highest_absent_scorer,
        dev_pos=8,
        dev_neg=8,
        seed=seed_val,
    )
    assert fit_calls == 0
    assert dropped_absent_id is not None
    assert xfer_fix2 is not None
    assert xfer_fix2["fit_aborted_incomplete_calibration"] is True
    assert xfer_fix2["completeness_ok"] is False
    assert xfer_fix2["tau_photo_dev_0fp_summary"]["threshold_logit"] is None
    comp2 = xfer_fix2["calibration_completeness"]
    assert comp2["pos_count"] == 8 and comp2["neg_count"] == 7
    assert comp2["missing_ids"] == [dropped_absent_id]

    # Fixture 3: short synthetic dev panel (119 pos + 30 neg instead of 120 + 30) -> stops BEFORE fitting!
    syn_ids_full, _, _ = eval_cli.expected_synthetic_dev_calibration_spec(n_present=120, n_absent=30)
    short_syn_recs = [
        {
            "case_id": cid,
            "present": idx < 120,
            "difficulty": "easy" if idx < 120 else "absent",
            "iou": 0.9 if idx < 120 else 0.0,
            "point_in": idx < 120,
            "conf_logit": 3.0 if idx < 120 else 0.2,
            "confidence": 0.95 if idx < 120 else 0.55,
        }
        for idx, cid in enumerate(syn_ids_full)
        if idx != 0  # drop 1 selected positive row
    ]
    syn_xfer_short = eval_cli.evaluate_synthetic_dev_transfer(
        dev_recs=short_syn_recs,
        target_recs=real_recs,
        expected_selected_ids=syn_ids_full,
        expected_pos_count=120,
        expected_neg_count=30,
    )
    assert fit_calls == 0
    assert syn_xfer_short["fit_aborted_incomplete_calibration"] is True
    assert syn_xfer_short["completeness_ok"] is False
    assert syn_xfer_short["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]["threshold_logit"] is None
    syn_comp = syn_xfer_short["calibration_completeness"]
    assert syn_comp["pos_count"] == 119 and syn_comp["neg_count"] == 30
    assert syn_comp["missing_ids"] == [syn_ids_full[0]]

    # Build verdicts under all 3 failure modes -> MUST hold promotion and Markdown rendering must NOT crash on None!
    import hashlib as _hl

    f1k_ids = [f"f1k_{i}" for i in range(1000)]
    rb_ids = [f"rb_{i}" for i in range(480)]
    mb_ids = [f"mb_{i}" for i in range(400)]
    aud_ids = [f"aud_{i}" for i in range(240)]
    rw_ids = [f"rw_{i}" for i in range(160)]
    syn_specs = {
        "fixed1k": {
            "expected_count": 1000,
            "expected_case_ids_sha256": eval_cli._case_ids_sha256(f1k_ids),
            "expected_content_identity_sha256": _hl.sha256(b"f1k").hexdigest(),
        },
        "real_box_cert_v2": {
            "expected_count": 480,
            "expected_n_present": 160,
            "expected_n_absent": 320,
            "expected_case_ids_sha256": eval_cli._case_ids_sha256(rb_ids),
            "expected_content_identity_sha256": _hl.sha256(b"rb").hexdigest(),
        },
        "multi_image_box_cert_v2": {
            "expected_count": 400,
            "expected_n_present": 200,
            "expected_n_absent": 200,
            "expected_case_ids_sha256": eval_cli._case_ids_sha256(mb_ids),
            "expected_content_identity_sha256": _hl.sha256(b"mb").hexdigest(),
        },
        "audio_decision_sealed_v1": {
            "expected_count": 240,
            "expected_case_ids_sha256": eval_cli._case_ids_sha256(aud_ids),
            "expected_content_identity_sha256": _hl.sha256(b"aud").hexdigest(),
        },
        "realworld_multimodal_v2": {
            "expected_count": 160,
            "expected_case_ids_sha256": eval_cli._case_ids_sha256(rw_ids),
            "expected_content_identity_sha256": _hl.sha256(b"rw").hexdigest(),
        },
    }

    def _base_panel_kwargs() -> dict[str, Any]:
        return {
            "inv": {"inventory_ok": True, "size_mb": 100.0, "total_tensors": 50, "has_mm_head": True},
            "fixed1k_res": {
                "rows_total": 1000,
                "rows_checked": 1000,
                "questions_checked": 2500,
                "rows_skipped": 0,
                "questions_skipped": 0,
                "max_abs_diff_raw_logits": 0.0,
                "max_abs_diff_calibrated_logits": 0.0,
                "max_abs_diff_probs": 0.0,
                "cobatched_pure_text_max_abs_diff_probs": 0.0,
                "exact_top1_agreement": 1.0,
                "parity_pass": True,
                "cobatch_checked": True,
                "coverage_ok": True,
                "non_finite_count": 0,
                "cobatch_non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    f1k_ids, expected_ids=f1k_ids, panel_name="fixed1k",
                    content_identity_sha256=syn_specs["fixed1k"]["expected_content_identity_sha256"], pinned_spec=syn_specs["fixed1k"]
                ),
            },
            "real_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 160, "n_absent": 320, "acc50": 0.90, "point_acc": 0.93, "miou": 0.72},
                "auroc": 0.985,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rb_ids, expected_ids=rb_ids, panel_name="real_box_cert_v2",
                    content_identity_sha256=syn_specs["real_box_cert_v2"]["expected_content_identity_sha256"], pinned_spec=syn_specs["real_box_cert_v2"]
                ),
            },
            "proc_meta": {
                "errors": 0,
                "non_finite_count": 0,
                "raw_metrics": {"n_present": 200, "n_absent": 200, "acc50": 0.975, "point_acc": 0.98, "miou": 0.81},
                "auroc": 0.995,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    mb_ids, expected_ids=mb_ids, panel_name="multi_image_box_cert_v2",
                    content_identity_sha256=syn_specs["multi_image_box_cert_v2"]["expected_content_identity_sha256"], pinned_spec=syn_specs["multi_image_box_cert_v2"]
                ),
            },
            "audio_res": {
                "n": 240, "correct": 216, "accuracy": 0.90, "brier": 0.05, "non_finite_count": 0, "by_family": {},
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    aud_ids, expected_ids=aud_ids, panel_name="audio_decision_sealed_v1",
                    content_identity_sha256=syn_specs["audio_decision_sealed_v1"]["expected_content_identity_sha256"], pinned_spec=syn_specs["audio_decision_sealed_v1"]
                ),
            },
            "rw_res": {
                "n": 160, "real_acc": 0.71, "blank_acc": 0.50, "swap_acc": 0.49, "real_minus_blank_lift_pp": 21.0,
                "real_minus_swap_lift_pp": 22.0, "flip_rate": 0.45, "non_finite_count": 0,
                "manifest_coverage": eval_cli.audit_panel_manifest_coverage(
                    rw_ids, expected_ids=rw_ids, panel_name="realworld_multimodal_v2",
                    content_identity_sha256=syn_specs["realworld_multimodal_v2"]["expected_content_identity_sha256"], pinned_spec=syn_specs["realworld_multimodal_v2"]
                ),
            },
            "pinned_manifest_specs": syn_specs,
        }

    ok_syn_cal = eval_cli.audit_calibration_completeness(
        "dev_cal_v2",
        expected_selected_ids=syn_ids_full,
        expected_pos_count=120,
        expected_neg_count=30,
        evaluated_records=[
            {"case_id": cid, "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52}
            for i, cid in enumerate(syn_ids_full)
        ],
    )
    ok_syn_xfer = {
        "fit_aborted_incomplete_calibration": False,
        "completeness_ok": True,
        "calibration_completeness": ok_syn_cal,
        "sealed_zero_leak_transfer": {
            "tau_dev_0fp_frozen": {"threshold_logit": 1.0, "gated_acc50": 0.95, "absent_fp_count": "0/200", "absent_fp_cp95_upper": 0.0149}
        },
    }
    ok_photo_xfer = {
        "cert_valid": True,
        "diagnostic_only_unverified_split": False,
        "fit_aborted_incomplete_calibration": False,
        "completeness_ok": True,
        "calibration_completeness": eval_cli.audit_calibration_completeness(
            "photo_box_dev",
            expected_selected_ids=[f"pdev_{i}" for i in range(16)],
            expected_pos_count=8,
            expected_neg_count=8,
            evaluated_records=[
                {"case_id": f"pdev_{i}", "present": i < 8, "conf_logit": 2.0 if i < 8 else 0.1, "confidence": 0.88 if i < 8 else 0.52}
                for i in range(16)
            ],
        ),
        "tau_photo_dev_0fp_summary": {
            "threshold_logit": 1.25, "present_recall_iou50": 0.89, "present_accept_rate": 0.91,
            "absent_fp_count": "0/320", "absent_fp_rate": 0.0, "absent_fp_cp95_upper": 0.0093,
        },
    }

    # Verdict check for Fixture 1 (undecodable Photo Box)
    v_fix1 = eval_cli.build_graft_eval_verdicts(
        **_base_panel_kwargs(),
        photo_dev_xfer=xfer_fix1,
        proc_xfer=ok_syn_xfer,
        photo_calibration_completeness=comp1,
        synthetic_calibration_completeness=ok_syn_cal,
    )
    assert v_fix1["promotion_eligible"] is False
    assert v_fix1["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("calibration_fit_aborted:photo_box_dev" in b for b in v_fix1["promotion_blockers"])
    base1 = _base_panel_kwargs()
    md_fix1 = eval_cli.format_graft_eval_markdown(
        {
            "timestamp_utc": "2026-12-06T01:20:00Z",
            "model_label": "fix1",
            **v_fix1,
            "safetensors_inventory": base1["inv"],
            "fixed1k_pure_text_invariance": base1["fixed1k_res"],
            "real_box_cert_v2": {**base1["real_meta"], "disjoint_dev_transfer": ok_syn_xfer, "disjoint_photo_dev_transfer": xfer_fix1},
            "multi_image_box_cert_v2": {**base1["proc_meta"], "disjoint_dev_transfer": ok_syn_xfer},
            "combined_box_cert_v2": {"disjoint_dev_transfer": ok_syn_xfer},
            "audio_decision_sealed_v1": base1["audio_res"],
            "realworld_multimodal_v2": base1["rw_res"],
        }
    )
    assert "HOLD_DO_NOT_PROMOTE" in md_fix1 and "ABORTED_INCOMPLETE_CALIBRATION" in md_fix1

    # Verdict check for Fixture 2 (dropped highest-scoring absent Photo Box row)
    v_fix2 = eval_cli.build_graft_eval_verdicts(
        **_base_panel_kwargs(),
        photo_dev_xfer=xfer_fix2,
        proc_xfer=ok_syn_xfer,
        photo_calibration_completeness=comp2,
        synthetic_calibration_completeness=ok_syn_cal,
    )
    assert v_fix2["promotion_eligible"] is False
    assert v_fix2["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("calibration_fit_aborted:photo_box_dev" in b for b in v_fix2["promotion_blockers"])

    # Verdict check for Fixture 3 (short synthetic dev panel)
    v_fix3 = eval_cli.build_graft_eval_verdicts(
        **_base_panel_kwargs(),
        photo_dev_xfer=ok_photo_xfer,
        proc_xfer=syn_xfer_short,
        photo_calibration_completeness=ok_photo_xfer["calibration_completeness"],
        synthetic_calibration_completeness=syn_comp,
    )
    assert v_fix3["promotion_eligible"] is False
    assert v_fix3["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert any("calibration_fit_aborted:dev_cal_v2" in b for b in v_fix3["promotion_blockers"])
    base3 = _base_panel_kwargs()
    md_fix3 = eval_cli.format_graft_eval_markdown(
        {
            "timestamp_utc": "2026-12-06T01:20:00Z",
            "model_label": "fix3",
            **v_fix3,
            "safetensors_inventory": base3["inv"],
            "fixed1k_pure_text_invariance": base3["fixed1k_res"],
            "real_box_cert_v2": {**base3["real_meta"], "disjoint_dev_transfer": syn_xfer_short, "disjoint_photo_dev_transfer": ok_photo_xfer},
            "multi_image_box_cert_v2": {**base3["proc_meta"], "disjoint_dev_transfer": syn_xfer_short},
            "combined_box_cert_v2": {"disjoint_dev_transfer": syn_xfer_short},
            "audio_decision_sealed_v1": base3["audio_res"],
            "realworld_multimodal_v2": base3["rw_res"],
        }
    )
    assert "HOLD_DO_NOT_PROMOTE" in md_fix3 and "ABORTED_INCOMPLETE_CALIBRATION" in md_fix3

    # Also prove missing synthetic_calibration_completeness receipt forces HOLD_DO_NOT_PROMOTE!
    ok_syn_no_receipt = {
        "sealed_zero_leak_transfer": {
            "tau_dev_0fp_frozen": {"threshold_logit": 1.0, "gated_acc50": 0.95, "absent_fp_count": "0/200", "absent_fp_cp95_upper": 0.0149}
        }
    }
    v_missing_syn = eval_cli.build_graft_eval_verdicts(
        **_base_panel_kwargs(),
        photo_dev_xfer=ok_photo_xfer,
        proc_xfer=ok_syn_no_receipt,
        photo_calibration_completeness=ok_photo_xfer["calibration_completeness"],
        synthetic_calibration_completeness=None,
    )
    assert v_missing_syn["promotion_eligible"] is False
    assert v_missing_syn["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert "calibration_completeness_missing:dev_cal_v2" in v_missing_syn["promotion_blockers"]


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed in this environment")
def test_fit_calibrators_stages_candidate_without_mutating_source_on_forced_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove --fit-calibrators uses a fresh durable empty dir, preserves source tokenizer bundle, and never mutates --ckpt-dir."""
    import hashlib as _hl
    import io
    import os
    import sys
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    import eval_herb_150m_ge2_graft as eval_cli
    import train_herb_150m_ge2_graft as graft_cli

    def _png_bytes(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, format="PNG")
        return buf.getvalue()

    graft_src, _, _ = _build_tiny_graft(seed=977)
    source_ckpt = graft_src.save_pretrained(tmp_path / "source_ckpt")
    # Distinctive source tokenizer bundle (different from reference --herb150m-dir!)
    source_tok_payloads = {
        "tokenizer.json": '{"version":"1.0","source_ckpt_marker":"SRC_TOKENIZER_V99","vocab":{"[SRC_TOK]":0}}\n',
        "tokenizer_config.json": '{"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":2048,"source_tag":"src"}\n',
        "special_tokens_map.json": '{"unk_token":"[SRC_UNK]"}\n',
        "configuration_ultrabert.py": "# source checkpoint custom tokenizer config hook\n",
    }
    for fname, body in source_tok_payloads.items():
        (source_ckpt / fname).write_text(body, encoding="utf-8")

    # Reference --herb150m-dir has COMPLETELY DIFFERENT tokenizer bytes
    ref_herb_dir = tmp_path / "ref_herb150m"
    ref_herb_dir.mkdir()
    ref_tok_payloads = {
        "tokenizer.json": '{"version":"1.0","ref_marker":"REF_DIFFERENT_BYTES","vocab":{"[REF_ONLY]":0}}\n',
        "tokenizer_config.json": '{"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":512,"ref_tag":"ref"}\n',
        "special_tokens_map.json": '{"unk_token":"[REF_UNK]"}\n',
    }
    for fname, body in ref_tok_payloads.items():
        (ref_herb_dir / fname).write_text(body, encoding="utf-8")
    _, ref_tok_bundle_sha = eval_cli.collect_tokenizer_bundle_hashes(ref_herb_dir)

    train_rows = [
        {
            "id": f"ptr_{i}",
            "coco_image_id": f"ptrcoco_{i}",
            "present": i < 4,
            "gt_box": [0.1, 0.1, 0.5, 0.5] if i < 4 else None,
            "image_bytes_list": [_png_bytes((200 + i, 10, 20)), _png_bytes((220 + i, 30, 40))],
        }
        for i in range(8)
    ]
    dev_rows = [
        {
            "id": f"pdev_{i}",
            "coco_image_id": f"pcoco_{i}",
            "present": i < 4,
            "gt_box": [0.1, 0.1, 0.5, 0.5] if i < 4 else None,
            "image_bytes_list": [_png_bytes((10 + i, 20, 30)), _png_bytes((40 + i, 50, 60))],
        }
        for i in range(8)
    ]
    train_pq = tmp_path / "photo_train.parquet"
    dev_pq = tmp_path / "photo_dev.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), str(train_pq))
    pq.write_table(pa.Table.from_pylist(dev_rows), str(dev_pq))

    graft_cli.write_checkpoint_photo_box_split_receipt(
        ckpt_dir=source_ckpt,
        train_rows=train_rows,
        dev_rows=dev_rows,
        train_parquet_paths=[train_pq],
        dev_parquet=dev_pq,
        split_audit={"disjoint_ok": True},
    )

    # Real local EG2 AutoProcessor bundle directory for deterministic SHA-256 verification
    eg2_proc_dir = tmp_path / "mock_eg2_proc"
    eg2_proc_dir.mkdir()
    eg2_proc_files = {
        "preprocessor_config.json": '{"image_mean":[0.5,0.5,0.5],"feature_size":128}\n',
        "processor_config.json": '{"processor_class":"Gemma4Processor"}\n',
        "image_processor_config.json": '{"size":{"height":224,"width":224}}\n',
        "feature_extractor_config.json": '{"sampling_rate":16000}\n',
    }
    for fname, body in eg2_proc_files.items():
        (eg2_proc_dir / fname).write_text(body, encoding="utf-8")
    expected_eg2_proc_info = eval_cli.collect_eg2_processor_bundle_hashes(eg2_proc_dir)
    assert len(expected_eg2_proc_info["eg2_processor_file_sha256s"]) == 4
    assert len(expected_eg2_proc_info["eg2_processor_bundle_sha256"]) == 64

    watched_files = ("model.safetensors", "config.json", "photo_box_split_receipt.json", *source_tok_payloads.keys())
    before_bytes = {f: (source_ckpt / f).read_bytes() for f in watched_files}
    before_hashes = eval_cli.collect_checkpoint_artifact_hashes(source_ckpt, eg2_proc_info=expected_eg2_proc_info)
    assert before_hashes["tokenizer_bundle_sha256"] is not None
    assert before_hashes["tokenizer_bundle_sha256"] != ref_tok_bundle_sha

    # Guard checks:
    # (1) Reject staging inside read-only --ckpt-dir
    with pytest.raises(ValueError, match="must NOT equal or reside inside"):
        eval_cli._resolve_calibrated_out_dir(
            source_ckpt_dir=source_ckpt,
            calibrated_out_dir=source_ckpt / "nested",
            out_json=tmp_path / "out" / "r.json",
        )
    # (2) Refuse deriving a fallback inside --ckpt-dir instead of silently spinning up a transient temp dir
    with pytest.raises(ValueError, match="Cannot derive a durable staged candidate directory inside read-only --ckpt-dir"):
        eval_cli._resolve_calibrated_out_dir(
            source_ckpt_dir=source_ckpt,
            calibrated_out_dir=None,
            out_json=source_ckpt / "report.json",
        )
    # (3) Fail cleanly if a source checkpoint lacks required tokenizer files when staging
    bare_src = graft_src.save_pretrained(tmp_path / "bare_src_no_tok")
    with pytest.raises(FileNotFoundError, match="lacks required tokenizer bundle file"):
        eval_cli.stage_calibrated_candidate_artifact(
            source_ckpt_dir=bare_src,
            calibrated_out_dir=tmp_path / "bare_stage_dest",
            graft=graft_src,
        )
    # (4) Atomic single-writer lock rejects pre-existing or raced destination directories cleanly
    raced_dest = tmp_path / "raced_empty_dest"
    raced_dest.mkdir()
    with pytest.raises(FileExistsError, match="single-writer atomic staging"):
        eval_cli.acquire_single_writer_calibrated_dir(raced_dest, source_ckpt_dir=source_ckpt)
    with pytest.raises(FileExistsError, match="single-writer atomic staging"):
        eval_cli.stage_calibrated_candidate_artifact(
            source_ckpt_dir=source_ckpt,
            calibrated_out_dir=raced_dest,
            graft=graft_src,
        )

    cert_dir = tmp_path / "cert_suite_v2"
    (cert_dir / "real_box_cert_v2").mkdir(parents=True)
    (cert_dir / "multi_image_box_cert_v2").mkdir(parents=True)
    (cert_dir / "realworld_multimodal_v2").mkdir(parents=True)
    (cert_dir / "real_box_cert_v2" / "manifest_cert_v2.jsonl").write_text("", encoding="utf-8")
    (cert_dir / "multi_image_box_cert_v2" / "manifest_cert_v2.jsonl").write_text("", encoding="utf-8")
    (cert_dir / "realworld_multimodal_v2" / "manifest.jsonl").write_text("", encoding="utf-8")
    out_dir = tmp_path / "durable_reports"
    out_json = out_dir / "eval_report.json"
    out_md = out_dir / "eval_report.md"

    orig_from_pretrained = eval_cli.Herb150mGe2Graft.from_pretrained
    loaded_dirs: list[Path] = []

    def _tiny_from_pretrained(cls_or_path: Any, ckpt_dir_arg: Any = None, **kwargs: Any) -> Herb150mGe2Graft:
        target = Path(ckpt_dir_arg if ckpt_dir_arg is not None else cls_or_path)
        loaded_dirs.append(target)
        return orig_from_pretrained(
            target,
            backbone_factory=lambda cfg: _MiniUltrabertModel(
                _MiniUltrabertConfig(
                    vocab_size=cfg.vocab_size,
                    hidden_size=cfg.text_hidden_size,
                    intermediate_size=cfg.intermediate_size,
                    num_hidden_layers=cfg.num_hidden_layers,
                    num_attention_heads=cfg.num_attention_heads,
                )
            ),
            vision_factory=lambda cfg: _MiniGemma4Vision(vis_dim=cfg.vision_hidden_size, in_dim=12, pooling_k=3),
            audio_factory=lambda cfg: _MiniGemma4Audio(in_dim=16, hidden_dim=cfg.audio_hidden_size, output_proj_dims=cfg.audio_output_dim),
            **{k: v for k, v in kwargs.items() if k in ("device", "dtype", "strict", "has_mm_head")},
        )

    monkeypatch.setattr(eval_cli.Herb150mGe2Graft, "from_pretrained", classmethod(_tiny_from_pretrained))
    tok_dirs: list[str] = []

    def _mock_tok_from_pretrained(p: Any, **_k: Any) -> Any:
        p_str = str(p)
        tok_dirs.append(p_str)
        tok_bytes = (Path(p_str) / "tokenizer.json").read_text(encoding="utf-8")
        return type("MockTok", (), {"source_path": p_str, "tokenizer_json_text": tok_bytes})()

    monkeypatch.setattr(eval_cli.AutoTokenizer, "from_pretrained", staticmethod(_mock_tok_from_pretrained))
    monkeypatch.setattr(eval_cli.AutoProcessor, "from_pretrained", staticmethod(lambda _p, **_k: object()))

    new_vis_a = [0.42, -0.15, 0.25]
    new_aud_a = [-0.31, 0.18, 0.09]
    fit_cal_calls = 0

    def _fake_fit_cal(graft_m: Herb150mGe2Graft, *_a: Any, **_k: Any) -> dict[str, Any]:
        nonlocal fit_cal_calls
        fit_cal_calls += 1
        with torch.no_grad():
            graft_m.modality_cal.vision_cal_a.copy_(torch.tensor(new_vis_a, dtype=torch.float32))
            graft_m.modality_cal.audio_cal_a.copy_(torch.tensor(new_aud_a, dtype=torch.float32))
            graft_m.modality_cal.sync_to_config(graft_m.config)
        return {"vision_cal": {"a": new_vis_a}, "audio_cal": {"a": new_aud_a}, "text_cal_preserved_exact": True}

    monkeypatch.setattr(eval_cli, "fit_modality_calibrator_on_dev", _fake_fit_cal)

    observed_cal_vals: dict[str, list[float]] = {}

    def _assert_calibrated(name: str, g_obj: Herb150mGe2Graft, tok_obj: Any = None) -> None:
        vals = [round(float(x), 5) for x in g_obj.modality_cal.vision_cal_a.detach().cpu().tolist()]
        assert vals == [round(v, 5) for v in new_vis_a], f"{name} ran on uncalibrated graft: {vals}"
        if tok_obj is not None:
            assert tok_obj.tokenizer_json_text == source_tok_payloads["tokenizer.json"], (
                f"{name} used wrong tokenizer payload!"
            )
        observed_cal_vals[name] = vals

    syn_ids, _, _ = eval_cli.expected_synthetic_dev_calibration_spec(n_present=120, n_absent=30)
    f1k_ids = [f"f1k_{i}" for i in range(1000)]

    def _fake_fixed1k(g_obj: Herb150mGe2Graft, tok_obj: Any, *_a: Any, **_k: Any) -> dict[str, Any]:
        _assert_calibrated("fixed1k", g_obj, tok_obj)
        return {
            "rows_total": 1000, "rows_checked": 1000, "questions_checked": 2500, "rows_skipped": 0, "questions_skipped": 0,
            "max_abs_diff_raw_logits": 0.0, "max_abs_diff_calibrated_logits": 0.0, "max_abs_diff_probs": 0.0,
            "cobatched_pure_text_max_abs_diff_probs": 0.0, "exact_top1_agreement": 1.0,
            "parity_pass": True, "cobatch_checked": True, "coverage_ok": True, "non_finite_count": 0, "cobatch_non_finite_count": 0,
            "manifest_coverage": eval_cli.audit_panel_manifest_coverage(f1k_ids, expected_ids=f1k_ids, panel_name="fixed1k"),
        }

    monkeypatch.setattr(eval_cli, "verify_fixed1k_pure_text_invariance", _fake_fixed1k)
    monkeypatch.setattr(eval_cli, "generate_multi_image_box_suite", lambda *_a, **_k: [])

    def _fake_box_scorer(g_obj: Herb150mGe2Graft, tok_obj: Any, *_a: Any, panel_name: str = "box_eval", **_k: Any) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        _assert_calibrated(panel_name, g_obj, tok_obj)
        if panel_name == "dev_cal_v2":
            recs = [{"case_id": cid, "present": i < 120, "difficulty": "easy" if i < 120 else "absent", "point_in": i < 120, "iou": 0.9 if i < 120 else 0.0, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52, "mask_max": 0.9 if i < 120 else 0.1, "mask_mean": 0.5 if i < 120 else 0.05} for i, cid in enumerate(syn_ids)]
            return {}, recs, {"errors": 0, "non_finite_count": 0}
        if panel_name == "real_box_cert_v2":
            recs = [{"case_id": f"rb_{i}", "present": i < 160, "difficulty": "easy" if i < 160 else "absent", "point_in": i < 160, "iou": 0.9 if i < 160 else 0.0, "conf_logit": 2.0 if i < 160 else 0.1, "confidence": 0.88 if i < 160 else 0.52, "mask_max": 0.9 if i < 160 else 0.1, "mask_mean": 0.5 if i < 160 else 0.05} for i in range(480)]
            return {}, recs, {"errors": 0, "non_finite_count": 0, "raw_metrics": {"n_present": 160, "n_absent": 320, "acc50": 0.9, "point_acc": 0.92, "miou": 0.72}, "auroc": 0.985}
        recs = [{"case_id": f"mb_{i}", "present": i < 200, "difficulty": "easy" if i < 200 else "absent", "point_in": i < 200, "iou": 0.95 if i < 200 else 0.0, "conf_logit": 2.0 if i < 200 else 0.1, "confidence": 0.88 if i < 200 else 0.52, "mask_max": 0.9 if i < 200 else 0.1, "mask_mean": 0.5 if i < 200 else 0.05} for i in range(400)]
        return {}, recs, {"errors": 0, "non_finite_count": 0, "raw_metrics": {"n_present": 200, "n_absent": 200, "acc50": 0.97, "point_acc": 0.98, "miou": 0.81}, "auroc": 0.995}

    monkeypatch.setattr(eval_cli, "score_graft_box_cases", _fake_box_scorer)

    expected_durable_prefix = f"{source_ckpt.name}_calibrated_candidate_{out_json.stem}_"
    photo_eval_ckpt_dirs: list[Path | None] = []

    def _fake_photo_xfer(**kwargs: Any) -> dict[str, Any]:
        ck_p = kwargs.get("ckpt_dir")
        photo_eval_ckpt_dirs.append(ck_p)
        assert ck_p is not None and ck_p.parent == out_dir and ck_p.name.startswith(expected_durable_prefix)
        # Verify the staged candidate's rebound receipt actually passes verify_checkpoint_photo_box_split_receipt!
        prov = graft_cli.verify_checkpoint_photo_box_split_receipt(
            ckpt_dir=ck_p,
            dev_parquet=dev_pq,
            dev_rows=dev_rows,
            train_parquet=train_pq,
        )
        assert prov["cert_valid"] is True
        return {
            "cert_valid": True,
            "diagnostic_only_unverified_split": False,
            "fit_aborted_incomplete_calibration": False,
            "completeness_ok": True,
            "calibration_completeness": eval_cli.audit_calibration_completeness(
                "photo_box_dev",
                expected_selected_ids=[f"pdev_{i}" for i in range(200)],
                expected_pos_count=120,
                expected_neg_count=80,
                evaluated_records=[{"case_id": f"pdev_{i}", "present": i < 120, "conf_logit": 2.0 if i < 120 else 0.1, "confidence": 0.88 if i < 120 else 0.52} for i in range(200)],
            ),
            "tau_photo_dev_0fp_summary": {
                "threshold_logit": 1.25, "present_recall_iou50": 0.89, "present_accept_rate": 0.91,
                "absent_fp_count": "0/320", "absent_fp_rate": 0.0, "absent_fp_cp95_upper": 0.0093,
            },
        }

    monkeypatch.setattr(eval_cli, "evaluate_photo_box_dev_transfer", _fake_photo_xfer)
    monkeypatch.setattr(
        eval_cli,
        "score_audio_sealed_graft",
        lambda g_obj, tok_obj, *_a, **_k: _assert_calibrated("audio", g_obj, tok_obj) or {"n": 240, "correct": 216, "accuracy": 0.9, "brier": 0.05, "non_finite_count": 0, "by_family": {}},
    )
    # Forced post-fit hold: RW-V2 fails minimum accuracy (0.40 < 0.6251) -> HOLD_DO_NOT_PROMOTE!
    monkeypatch.setattr(
        eval_cli,
        "score_realworld_v2_graft",
        lambda g_obj, tok_obj, *_a, **_k: _assert_calibrated("rw_v2", g_obj, tok_obj) or {
            "n": 160, "real_acc": 0.40, "blank_acc": 0.40, "swap_acc": 0.40,
            "real_minus_blank_lift_pp": 0.0, "real_minus_swap_lift_pp": 0.0, "flip_rate": 0.1, "non_finite_count": 0,
        },
    )

    # 3a. Targeting a pre-populated non-empty destination MUST refuse BEFORE calibration!
    nonempty_dest = tmp_path / "stale_dest"
    nonempty_dest.mkdir()
    stale_file = nonempty_dest / "stale_marker.txt"
    stale_file.write_text("DO_NOT_OVERWRITE_STALE", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_herb_150m_ge2_graft.py",
            "--ckpt-dir", str(source_ckpt),
            "--herb150m-dir", str(ref_herb_dir),
            "--eg2-proc-dir", str(eg2_proc_dir),
            "--fixed1k", str(tmp_path / "fixed1k.jsonl.gz"),
            "--cert-dir", str(cert_dir),
            "--audio-sealed-dir", str(tmp_path / "audio_sealed"),
            "--photo-box-parquet", str(train_pq),
            "--photo-box-dev-parquet", str(dev_pq),
            "--fit-calibrators",
            "--calibrated-out-dir", str(nonempty_dest),
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
    )
    with pytest.raises(FileExistsError, match="single-writer atomic staging"):
        eval_cli.main()
    assert fit_cal_calls == 0
    assert stale_file.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE_STALE"
    assert sorted(p.name for p in nonempty_dest.iterdir()) == ["stale_marker.txt"]
    loaded_dirs.clear()
    tok_dirs.clear()

    # 3b. Clean run omitting --calibrated-out-dir derives durable unique disjoint destination under --out-json parent!
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_herb_150m_ge2_graft.py",
            "--ckpt-dir", str(source_ckpt),
            "--herb150m-dir", str(ref_herb_dir),
            "--eg2-proc-dir", str(eg2_proc_dir),
            "--fixed1k", str(tmp_path / "fixed1k.jsonl.gz"),
            "--cert-dir", str(cert_dir),
            "--audio-sealed-dir", str(tmp_path / "audio_sealed"),
            "--photo-box-parquet", str(train_pq),
            "--photo-box-dev-parquet", str(dev_pq),
            "--fit-calibrators",
            "--require-promotion-eligible",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
    )

    # Lock source_ckpt strictly read-only at OS permission level during CLI execution!
    for fname in os.listdir(source_ckpt):
        os.chmod(source_ckpt / fname, 0o444)
    os.chmod(source_ckpt, 0o555)
    try:
        rc = eval_cli.main()
    finally:
        os.chmod(source_ckpt, 0o755)
        for fname in os.listdir(source_ckpt):
            os.chmod(source_ckpt / fname, 0o644)

    # Forced post-fit hold triggers exit code 2 (`HOLD_DO_NOT_PROMOTE`)
    assert rc == 2

    # 1. Source --ckpt-dir MUST be 100% byte-identical before vs after!
    for f in watched_files:
        after_b = (source_ckpt / f).read_bytes()
        assert after_b == before_bytes[f], f"Source {f} mutated!"
        assert _hl.sha256(after_b).hexdigest() == _hl.sha256(before_bytes[f]).hexdigest()

    # 2. Durable unique staged candidate directory STILL EXISTS on disk after main() exits with valid bound receipt, source tokenizer & EG2 processor hashes!
    report = json.loads(out_json.read_text(encoding="utf-8"))
    actual_durable_staged = Path(report["evaluated_checkpoint_dir"])
    assert actual_durable_staged.parent == out_dir and actual_durable_staged.name.startswith(expected_durable_prefix)
    assert actual_durable_staged.is_dir()
    assert eval_cli.verify_safetensors_inventory(actual_durable_staged)["inventory_ok"] is True
    assert graft_cli.verify_checkpoint_photo_box_split_receipt(
        ckpt_dir=actual_durable_staged, dev_parquet=dev_pq, dev_rows=dev_rows, train_parquet=train_pq
    )["cert_valid"] is True
    for fname, body in source_tok_payloads.items():
        assert (actual_durable_staged / fname).read_text(encoding="utf-8") == body

    # Verify EG2 processor identity recorded inside staged receipt too!
    staged_receipt_obj = json.loads((actual_durable_staged / "photo_box_split_receipt.json").read_text(encoding="utf-8"))
    assert staged_receipt_obj["eg2_processor_bundle_sha256"] == expected_eg2_proc_info["eg2_processor_bundle_sha256"]
    assert staged_receipt_obj["eg2_processor_file_sha256s"] == expected_eg2_proc_info["eg2_processor_file_sha256s"]
    assert staged_receipt_obj["eg2_processor_source"] == str(eg2_proc_dir)

    # 3. Both source & evaluated artifact hashes recorded cleanly, matching source tokenizer + EG2 processor bundle & new weights/receipt!
    assert report["promotion_verdict"] == "HOLD_DO_NOT_PROMOTE"
    assert report["promotion_eligible"] is False
    assert report["checkpoint_dir"] == str(source_ckpt)
    assert report["eg2_processor_bundle"] == expected_eg2_proc_info
    assert report["source_artifact_hashes"] == before_hashes
    ev_h = report["evaluated_artifact_hashes"]
    assert ev_h == eval_cli.collect_checkpoint_artifact_hashes(actual_durable_staged, eg2_proc_info=expected_eg2_proc_info)
    assert ev_h["tokenizer_bundle_sha256"] == before_hashes["tokenizer_bundle_sha256"]
    assert ev_h["tokenizer_file_sha256s"] == before_hashes["tokenizer_file_sha256s"]
    assert ev_h["tokenizer_bundle_sha256"] != ref_tok_bundle_sha
    assert ev_h["eg2_processor_bundle_sha256"] == expected_eg2_proc_info["eg2_processor_bundle_sha256"]
    assert ev_h["eg2_processor_file_sha256s"] == expected_eg2_proc_info["eg2_processor_file_sha256s"]
    assert ev_h["config_sha256"] != before_hashes["config_sha256"]
    assert ev_h["safetensors_sha256"] != before_hashes["safetensors_sha256"]
    assert ev_h["split_receipt_sha256"] != before_hashes["split_receipt_sha256"]
    assert ev_h["split_receipt_file_sha256"] != before_hashes["split_receipt_file_sha256"]
    assert loaded_dirs == [source_ckpt, actual_durable_staged]
    assert tok_dirs == [str(source_ckpt), str(actual_durable_staged)]
    assert photo_eval_ckpt_dirs == [actual_durable_staged]
    assert set(observed_cal_vals.keys()) >= {"fixed1k", "dev_cal_v2", "real_box_cert_v2", "multi_image_box_cert_v2", "audio", "rw_v2"}
    assert report["eg2_processor_provenance_kind"] == "verified_nonempty_asset_manifest"
    assert report["eg2_processor_bundle"]["eg2_processor_provenance_kind"] == "verified_nonempty_asset_manifest"
    assert report["eg2_processor_bundle"]["eg2_processor_snapshot"]["provenance_kind"] == "verified_nonempty_asset_manifest"
    assert isinstance(report.get("runtime_versions"), dict) and "python" in report["runtime_versions"]


def test_eg2_processor_provenance_kind_and_fallback_blocker(tmp_path: Path) -> None:
    """Verify real non-empty EG2 asset manifests pass provenance while fallback/empty manifests hold promotion."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_herb_150m_ge2_graft as eval_cli

    # 1. Real non-empty asset manifest on disk -> verified_nonempty_asset_manifest
    real_dir = tmp_path / "eg2_real"
    real_dir.mkdir()
    (real_dir / "preprocessor_config.json").write_text('{"size": 896}\n', encoding="utf-8")
    (real_dir / "processor_config.json").write_text('{"processor_class": "Gemma4Processor"}\n', encoding="utf-8")
    real_info = eval_cli.collect_eg2_processor_bundle_hashes(real_dir)
    assert real_info["eg2_processor_provenance_kind"] == "verified_nonempty_asset_manifest"
    assert real_info["eg2_processor_snapshot"]["provenance_kind"] == "verified_nonempty_asset_manifest"
    assert real_info["eg2_processor_snapshot"]["asset_files_count"] == 2
    assert isinstance(real_info["runtime_versions"], dict) and "python" in real_info["runtime_versions"]

    # 2. Missing asset dir (string-only fallback) -> fallback_source_string_only + promotion hold
    fallback_info = eval_cli.collect_eg2_processor_bundle_hashes("google/nonexistent-eg2-fallback-only")
    assert fallback_info["eg2_processor_provenance_kind"] == "fallback_source_string_only"
    assert fallback_info["eg2_processor_file_sha256s"] == {}

    # 3. Zero-byte empty asset manifest -> MUST NOT verify!
    empty_dir = tmp_path / "eg2_empty"
    empty_dir.mkdir()
    (empty_dir / "preprocessor_config.json").write_text("", encoding="utf-8")
    empty_info = eval_cli.collect_eg2_processor_bundle_hashes(empty_dir)
    assert empty_info["eg2_processor_provenance_kind"] == "fallback_source_string_only"
    assert empty_info["eg2_processor_file_sha256s"] == {}
