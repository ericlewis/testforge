"""Tests for decoupled Stage-3 `box_lora` (`BoxLoRALinear`) + zero-drift invariants."""

from __future__ import annotations

import torch
import torch.nn as nn

from testforge.modeling.box_lora import (
    BoxLoRALinear,
    attach_box_lora,
    box_lora_context,
    extract_box_lora_state_dict,
)
from testforge.modeling.herb_omni_v3 import (
    ModalityLoRALinear,
    attach_modality_lora,
    modality_lora_context,
)


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.o_proj(self.self_attn.q_proj(x) + self.self_attn.v_proj(x))
        m = self.mlp.down_proj(self.mlp.gate_proj(h) * self.mlp.up_proj(h))
        return x + h + m


class _DummyBackbone(nn.Module):
    def __init__(self, n_layers: int = 2, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(hidden, inter) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_box_lora_zero_drift_on_text_and_modality_vqa() -> None:
    torch.manual_seed(0)
    backbone = _DummyBackbone(n_layers=2, hidden=32, inter=64)
    mod_loras = attach_modality_lora(backbone, rank=8, alpha=8.0)
    assert len(mod_loras) == 14
    with torch.no_grad():
        for m in mod_loras:
            m.lora_B.normal_(std=0.05)

    x = torch.randn(2, 5, 32)
    with modality_lora_context(False):
        text_ref = backbone(x).detach()
    with modality_lora_context(True):
        vqa_ref = backbone(x).detach()
    assert (vqa_ref - text_ref).abs().max().item() > 1e-3

    box_loras = attach_box_lora(backbone, rank=4, alpha=4.0)
    assert len(box_loras) == 14
    with torch.no_grad():
        for b in box_loras:
            b.box_lora_B.normal_(std=0.05)

    with modality_lora_context(False), box_lora_context(False):
        text_after = backbone(x).detach()
    with modality_lora_context(True), box_lora_context(False):
        vqa_after = backbone(x).detach()
    with modality_lora_context(True), box_lora_context(True):
        box_after = backbone(x).detach()

    assert (text_after - text_ref).abs().max().item() == 0.0
    assert (vqa_after - vqa_ref).abs().max().item() == 0.0
    assert (box_after - vqa_ref).abs().max().item() > 1e-3


def test_extract_box_lora_state_dict_flat_candle_keys() -> None:
    backbone = _DummyBackbone(n_layers=1, hidden=16, inter=32)
    attach_modality_lora(backbone, rank=4, alpha=4.0)
    attach_box_lora(backbone, rank=4, alpha=4.0)
    sd = extract_box_lora_state_dict(backbone, dtype=torch.bfloat16, flat_candle_keys=True)
    assert len(sd) == 14
    assert "layers.0.self_attn.q_proj.lora_A" in sd
    assert "layers.0.self_attn.q_proj.lora_B" in sd
    assert all(v.dtype == torch.bfloat16 for v in sd.values())
    assert all("box_lora" not in k for k in sd)


def test_two_phase_stage3_param_groups_zero_wd_and_reload() -> None:
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    for p in (str(repo / "src"), str(repo / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from testforge.training.losses import audit_zero_wd_names
    from train_omni_v3_stage3_box import (
        build_stage3_box_arg_parser,
        build_stage3_param_groups,
        load_box_lora_state_dict_into_model,
        select_stage3_checkpoint_score,
    )

    class _MiniOmni(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _DummyBackbone(n_layers=1, hidden=16, inter=32)
            self.box_head = nn.Module()
            self.box_head.norm = nn.LayerNorm(16)
            self.box_head.proj = nn.Linear(16, 4)

    m = _MiniOmni()
    attach_modality_lora(m.backbone, rank=4, alpha=4.0)
    attach_box_lora(m.backbone, rank=4, alpha=4.0)

    # Phase 1: box_lora FROZEN, only box_head.* trainable, zero-WD audited
    g1, lora1, head1 = build_stage3_param_groups(m, train_box_lora=False, lr_box_head=1.5e-3)
    assert audit_zero_wd_names(g1) == []
    assert lora1 == []
    assert len(head1) > 0
    for name, p in m.named_parameters():
        if name.endswith(".box_lora_A") or name.endswith(".box_lora_B"):
            assert not p.requires_grad
        elif name.startswith("box_head."):
            assert p.requires_grad
        else:
            assert not p.requires_grad

    # Phase 2: low-LR box_lora unfrozen alongside box_head, zero-WD audited
    g2, lora2, head2 = build_stage3_param_groups(
        m, train_box_lora=True, lr_box_head=3.0e-4, lr_box_lora=5.0e-5
    )
    assert audit_zero_wd_names(g2) == []
    assert len(lora2) == 14
    assert len(head2) == len(head1)
    assert any(g["name"] == "box_lora" and abs(g["lr"] - 5.0e-5) < 1e-12 for g in g2)

    # Flat Candle-key reload round-trip
    with torch.no_grad():
        for p in lora2:
            p.fill_(0.125)
    flat_sd = extract_box_lora_state_dict(m.backbone, dtype=torch.bfloat16, flat_candle_keys=True)
    with torch.no_grad():
        for p in lora2:
            p.zero_()
    reloaded = load_box_lora_state_dict_into_model(m, flat_sd)
    assert reloaded == 14
    assert all(torch.allclose(p, torch.full_like(p, 0.125), atol=1e-3) for p in lora2)

    # Checkpoint selector penalizes absent_fp_rate > 0.10
    s_clean = select_stage3_checkpoint_score(0.54, 0.05, max_absent_fp=0.10)
    s_noisy = select_stage3_checkpoint_score(0.56, 0.45, max_absent_fp=0.10)
    assert s_clean > s_noisy

    # CLI backward compatibility with launch_omniv3_wave35_8gpu.sh
    args = build_stage3_box_arg_parser().parse_args(
        [
            "--base-v114", "a", "--omni-v21", "b", "--w25-ckpt", "c",
            "--sealed-box-manifest", "d", "--out-dir", "e",
            "--steps", "1600", "--lr-box-lora", "5e-5", "--lr-box-head", "1.5e-3",
        ]
    )
    assert args.phase1_head_steps == 800
    assert args.reinit_box_head is True
    assert abs(args.lr_box_lora - 5.0e-5) < 1e-12


def test_stage3_box_loss_and_balanced_sampler() -> None:
    import random
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    for p in (str(repo / "src"), str(repo / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from train_omni_v3_stage3_box import (
        compute_stage3_box_loss,
        generate_diverse_clutter_or_shelf_pair,
        sample_balanced_box_pair,
    )

    r_gen = random.Random(7)
    p_pres = generate_diverse_clutter_or_shelf_pair(r_gen, want_absent=False)
    assert p_pres["present"] is True and p_pres["gt_box"] is not None and len(p_pres["gt_box"]) == 4
    p_abs = generate_diverse_clutter_or_shelf_pair(r_gen, want_absent=True)
    assert p_abs["present"] is False and p_abs["gt_box"] is None

    hp, wp = 8, 8
    mask_logits = torch.zeros((hp, wp), requires_grad=True)
    box = torch.tensor([0.2, 0.2, 0.6, 0.6], requires_grad=True)
    conf_logit = torch.tensor(0.0, requires_grad=True)
    edge = torch.zeros(hp, requires_grad=True)
    bout = {
        "box": box,
        "mask_logits": mask_logits,
        "conf_logit": conf_logit,
        "y_top_logits": edge,
        "y_bot_logits": edge,
        "x_left_logits": edge,
        "x_right_logits": edge,
    }
    lp = compute_stage3_box_loss(bout, [0.25, 0.25, 0.55, 0.55], present=True, step=200)
    assert lp["dice"].item() > 0.0 and lp["box"].item() > 0.0
    lp["loss"].backward()
    assert mask_logits.grad is not None and box.grad is not None and conf_logit.grad is not None

    la = compute_stage3_box_loss(bout, None, present=False, step=200, absent_conf_weight=2.2)
    assert la["box"].item() == 0.0 and la["conf"].item() > 0.0

    # Balanced sampler honors absent_prob even when underlying generator ignores absent_prob 75% of the time
    def _stub_gen(rng: random.Random, _bg: object, *, absent_prob: float = 0.2) -> dict:
        is_abs = rng.random() < (0.20 if rng.random() < 0.75 else absent_prob)
        return {"scene": "s", "exemplar": "e", "present": not is_abs, "gt_box": None if is_abs else [0.1, 0.1, 0.4, 0.4]}

    r = random.Random(123)
    abs_cnt = sum(1 for _ in range(200) if not sample_balanced_box_pair(r, absent_prob=0.40, base_generator=_stub_gen)["present"])
    assert 60 <= abs_cnt <= 105, f"Expected ~40% absent (80/200), got {abs_cnt}/200"


def test_spatial_box_head_v3_peak_window_focuses_on_cross_ref_and_preserves_single_image() -> None:
    from testforge.modeling.herb_omni_v3 import SpatialBoxHeadV3

    torch.manual_seed(42)
    head = SpatialBoxHeadV3(vis_dim=32, text_dim=32, hidden_dim=32).eval()
    hp, wp = 8, 8
    ctx = torch.randn(16, 32)
    # Create a distinct target patch at (1, 1) matching the reference exemplar, surrounded by uniform patches
    vis = torch.zeros(hp * wp, 32)
    vis[:, 0] = 1.0
    ref = torch.zeros(9, 32)
    ref[:, 1] = 1.0
    vis[1 * wp + 1] = ref[4]

    with torch.no_grad():
        out_single = head.forward_single(ctx, 4, 4, vis, hp, wp, ref_vis_patches=None)
        out_cross = head.forward_single(ctx, 4, 4, vis, hp, wp, ref_vis_patches=[ref], ref_grids=[(3, 3)])

    # Cross-ref box center should lock cleanly near top-left peak (1.5/8 = 0.1875)
    cb = out_cross["box"].tolist()
    cy, cx = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
    assert cy < 0.40 and cx < 0.40, f"Expected cross-ref box near (0.19, 0.19), got center=({cy:.2f}, {cx:.2f})"
    assert out_single["box"].shape == (4,)


