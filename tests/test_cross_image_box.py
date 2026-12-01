"""Unit tests for CrossImageBoxAdapter, SpatialBoxHeadV25 (including Candle Rust spec parity pins), and zoom helpers."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


if _HAS_TORCH:
    from testforge.modeling.cross_image_box import (
        CrossImageBoxAdapter,
        CrossRefResidualModule,
        SpatialBoxHeadV25,
        box_iou_and_giou,
        clamp_valid_box,
        compute_cross_image_similarity_maps,
        compute_spec_similarity_map,
        compute_zoom_crop_window,
        extract_box_from_similarity_map,
        lower_median,
        map_crop_box_to_full,
    )

    class _MiniSpatialBoxHead(nn.Module):
        """Compact SpatialBoxHead with exact attribute layout of herb-omni v2.1 for parity testing."""

        def __init__(self, vis_dim: int = 32, text_dim: int = 32, hidden_dim: int = 32, num_heads: int = 4) -> None:
            super().__init__()
            self.vis_dim = vis_dim
            self.text_dim = text_dim
            self.hidden_dim = hidden_dim

            self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, hidden_dim))
            self.vis_raw_proj = nn.Linear(vis_dim, hidden_dim, bias=False)
            self.mag_proj = nn.Linear(1, hidden_dim)
            self.ctx_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))
            self.q_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))
            self.q_raw_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))
            self.coord_proj = nn.Sequential(nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

            self.align_v = nn.Linear(hidden_dim, hidden_dim)
            self.align_q = nn.Linear(hidden_dim, hidden_dim)
            self.align_bias = nn.Parameter(torch.tensor(-2.0))

            self.xattn1 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            self.xnorm1 = nn.LayerNorm(hidden_dim)
            self.xffn1 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))

            self.v_sattn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            self.v_snorm = nn.LayerNorm(hidden_dim)
            self.v_sffn = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))

            self.xattn2 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            self.xnorm2 = nn.LayerNorm(hidden_dim)
            self.xffn2 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))

            self.q_film = nn.Linear(hidden_dim, hidden_dim * 2)
            self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.mask_head = nn.Sequential(nn.Conv2d(hidden_dim + 1, hidden_dim // 2, kernel_size=3, padding=1), nn.GELU(), nn.Conv2d(hidden_dim // 2, 1, kernel_size=1))

            edge_in = hidden_dim * 3 + 2
            self.y_head = nn.Sequential(nn.LayerNorm(edge_in), nn.Linear(edge_in, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4))
            self.x_head = nn.Sequential(nn.LayerNorm(edge_in), nn.Linear(edge_in, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4))
            self.conf_head = nn.Sequential(nn.LayerNorm(hidden_dim * 2 + 10), nn.Linear(hidden_dim * 2 + 10, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

        def forward_single(
            self,
            vis_patches: torch.Tensor,
            hp: int,
            wp: int,
            ctx_vis: torch.Tensor,
            hg: int,
            wg: int,
            q_tokens: torch.Tensor,
            q_raw_tokens: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            dev = vis_patches.device
            vp = vis_patches[: hp * wp].float()
            cv = ctx_vis[: hg * wg].float()
            qt = q_tokens.float()
            log_mag = torch.log1p(vp.norm(dim=-1, keepdim=True))
            log_mag = (log_mag - log_mag.mean(dim=0, keepdim=True)) / log_mag.std(dim=0, keepdim=True).clamp(min=1e-4)
            cv_2d = self.ctx_proj(cv).view(hg, wg, self.hidden_dim).permute(2, 0, 1).unsqueeze(0)
            cv_up = F.interpolate(cv_2d, size=(hp, wp), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0).reshape(hp * wp, self.hidden_dim)
            ys = (torch.arange(hp, device=dev, dtype=torch.float32) + 0.5) / float(hp)
            xs = (torch.arange(wp, device=dev, dtype=torch.float32) + 0.5) / float(wp)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([yy, xx, yy - 0.5, xx - 0.5], dim=-1).reshape(hp * wp, 4)
            f_vis = self.vis_proj(vp) + self.vis_raw_proj(vp * 0.04) + self.mag_proj(log_mag) + cv_up
            f = f_vis + self.coord_proj(coords)
            qf = self.q_proj(qt)
            if q_raw_tokens is not None and int(q_raw_tokens.shape[0]) == int(qt.shape[0]):
                qf = qf + self.q_raw_proj(q_raw_tokens.float())
            qf = qf.unsqueeze(0)
            q_pool = qf.mean(dim=1)
            va = F.normalize(self.align_v(f_vis), dim=-1)
            qa = F.normalize(self.align_q(q_pool), dim=-1)
            align_logits = ((va @ qa.T).squeeze(-1) * 10.0 + self.align_bias).view(hp, wp)
            f_seq = f.unsqueeze(0)
            a1, _ = self.xattn1(self.xnorm1(f_seq), qf, qf, need_weights=False)
            f_seq = f_seq + a1
            f_seq = f_seq + self.xffn1(f_seq)
            sa, _ = self.v_sattn(self.v_snorm(f_seq), self.v_snorm(f_seq), self.v_snorm(f_seq), need_weights=False)
            f_seq = f_seq + sa
            f_seq = f_seq + self.v_sffn(f_seq)
            a2, _ = self.xattn2(self.xnorm2(f_seq), qf, qf, need_weights=False)
            f_seq = f_seq + a2
            f_seq = f_seq + self.xffn2(f_seq)
            gamma, beta = self.q_film(q_pool).chunk(2, dim=-1)
            f_seq = f_seq * (1.0 + 0.2 * torch.tanh(gamma).unsqueeze(1)) + 0.2 * beta.unsqueeze(1)
            f_2d = self.conv2(self.conv1(f_seq.squeeze(0).view(hp, wp, self.hidden_dim).permute(2, 0, 1).unsqueeze(0))).squeeze(0)
            mask_logits = self.mask_head(torch.cat([f_2d, align_logits.unsqueeze(0)], dim=0).unsqueeze(0)).squeeze(0).squeeze(0)
            mask_prob = torch.sigmoid(mask_logits)
            f_masked = f_2d * mask_prob.unsqueeze(0)
            y_feat = torch.cat([f_2d.mean(dim=2), f_2d.amax(dim=2), f_masked.mean(dim=2), mask_prob.mean(dim=1).unsqueeze(0), mask_prob.amax(dim=1).unsqueeze(0)], dim=0).transpose(0, 1)
            x_feat = torch.cat([f_2d.mean(dim=1), f_2d.amax(dim=1), f_masked.mean(dim=1), mask_prob.mean(dim=0).unsqueeze(0), mask_prob.amax(dim=0).unsqueeze(0)], dim=0).transpose(0, 1)
            y_out, x_out = self.y_head(y_feat), self.x_head(x_feat)
            p_top, p_bot = F.softmax(y_out[:, 0], dim=0), F.softmax(y_out[:, 1], dim=0)
            p_left, p_right = F.softmax(x_out[:, 0], dim=0), F.softmax(x_out[:, 1], dim=0)
            dy, dx = 0.5 / float(hp), 0.5 / float(wp)
            top_raw = (p_top * (ys + dy * torch.tanh(y_out[:, 2]))).sum()
            bot_raw = (p_bot * (ys + dy * torch.tanh(y_out[:, 3]))).sum()
            left_raw = (p_left * (xs + dx * torch.tanh(x_out[:, 2]))).sum()
            right_raw = (p_right * (xs + dx * torch.tanh(x_out[:, 3]))).sum()
            box = clamp_valid_box(torch.stack([top_raw, left_raw, bot_raw, right_raw], dim=0))
            top, left, bottom, right = box.unbind(0)
            in_y = torch.sigmoid((ys - top) * (hp * 2.0)) * torch.sigmoid((bottom - ys) * (hp * 2.0))
            in_x = torch.sigmoid((xs - left) * (wp * 2.0)) * torch.sigmoid((right - xs) * (wp * 2.0))
            box_w = (in_y[:, None] * in_x[None, :])
            box_w = box_w / box_w.sum().clamp(min=1e-6)
            region_feat = (f_2d * box_w.unsqueeze(0)).sum(dim=(1, 2))
            def _sharp(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ent = -(p * p.clamp(min=1e-8).log()).sum() / max(math.log(max(2, p.numel())), 1e-6)
                return p.max(), 1.0 - ent
            s_t, e_t = _sharp(p_top)
            s_b, e_b = _sharp(p_bot)
            s_l, e_l = _sharp(p_left)
            s_r, e_r = _sharp(p_right)
            stats = torch.stack([s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, mask_prob.max(), (mask_prob * box_w).sum()], dim=0)
            conf_logit = self.conf_head(torch.cat([region_feat, q_pool.squeeze(0), stats], dim=0)).squeeze(-1)
            return {"box": box, "conf_logit": conf_logit, "mask_logits": mask_logits, "align_logits": align_logits}


@unittest.skipUnless(_HAS_TORCH, "PyTorch is required for CrossImageBoxAdapter tests")
class TestCrossImageBox(unittest.TestCase):
    def test_single_image_identity_passthrough(self) -> None:
        torch.manual_seed(7)
        base = _MiniSpatialBoxHead(vis_dim=32, text_dim=32, hidden_dim=32, num_heads=4)
        v25 = SpatialBoxHeadV25(base, vis_dim=32, text_dim=32, adapter_dim=32, adapter_heads=4, freeze_base=True)

        for p in v25.base_head.parameters():
            self.assertFalse(p.requires_grad)
        for p in v25.cross_ref.parameters():
            self.assertTrue(p.requires_grad)
        for p in v25.adapter.parameters():
            self.assertTrue(p.requires_grad)

        vis = torch.randn(48, 32)
        ctx = torch.randn(12, 32)
        q = torch.randn(5, 32)
        q_raw = torch.randn(5, 32)

        ref_out = base.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw)
        out_none = v25.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw, ref_vis_patches=None)
        out_empty = v25.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw, ref_vis_patches=[])

        self.assertTrue(torch.equal(out_none["box"], ref_out["box"]))
        self.assertTrue(torch.equal(out_none["conf_logit"], ref_out["conf_logit"]))
        self.assertTrue(torch.equal(out_empty["box"], ref_out["box"]))
        self.assertTrue(torch.equal(out_empty["conf_logit"], ref_out["conf_logit"]))

    def test_rust_serving_spec_parity_pins_and_safetensors_keys(self) -> None:
        torch.manual_seed(13)
        # Pin 4: lower_median parity on even & odd lengths
        even_t = torch.tensor([10.0, 2.0, 8.0, 4.0])  # sorted=[2,4,8,10], index (4-1)//2 = 1 -> 4.0
        odd_t = torch.tensor([9.0, 1.0, 5.0])         # sorted=[1,5,9], index (3-1)//2 = 1 -> 5.0
        self.assertAlmostEqual(float(lower_median(even_t).item()), 4.0, places=6)
        self.assertAlmostEqual(float(lower_median(odd_t).item()), 5.0, places=6)

        # Pin 2: Exact 12 safetensors keys, shapes, GroupNorm(8, D, eps=1e-5), GELU, zero-init
        cr = CrossRefResidualModule(hidden_dim=320, num_groups=8)
        sd = cr.export_safetensors_dict()
        expected_shapes = {
            "box_head.cross_ref.sim_proj.0.weight": (320, 4, 3, 3),
            "box_head.cross_ref.sim_proj.0.bias": (320,),
            "box_head.cross_ref.sim_proj.1.weight": (320,),
            "box_head.cross_ref.sim_proj.1.bias": (320,),
            "box_head.cross_ref.sim_proj.3.weight": (320, 320, 1, 1),
            "box_head.cross_ref.sim_proj.3.bias": (320,),
            "box_head.cross_ref.align_w": (4,),
            "box_head.cross_ref.align_b": (),
            "box_head.cross_ref.conf_delta.0.weight": (320, 4),
            "box_head.cross_ref.conf_delta.0.bias": (320,),
            "box_head.cross_ref.conf_delta.2.weight": (1, 320),
            "box_head.cross_ref.conf_delta.2.bias": (1,),
        }
        self.assertEqual(set(sd.keys()), set(expected_shapes.keys()))
        for k, shp in expected_shapes.items():
            self.assertEqual(tuple(sd[k].shape), shp)
            self.assertEqual(sd[k].dtype, torch.float32)

        # Verify zero-init gives exact zero residual before training
        sim_map, sim_stats = compute_spec_similarity_map(torch.randn(48, 64), 6, 8, [torch.randn(16, 64)])
        self.assertEqual(tuple(sim_map.shape), (4, 6, 8))
        self.assertEqual(tuple(sim_stats.shape), (4,))
        self.assertEqual(float(cr.project_sim_to_vis(sim_map).abs().max().item()), 0.0)
        self.assertEqual(float(cr.align_residual(sim_map).abs().max().item()), 0.0)
        self.assertEqual(float(cr.conf_residual(sim_stats).abs().max().item()), 0.0)

        # Pin 1 & Pin 3: zero-init cross_ref with ref_ctx_vis=None matches base_head bit-closely,
        # and with ref_ctx_vis present applies q_raw_proj strictly to text slice (no bias leak)
        base = _MiniSpatialBoxHead(vis_dim=32, text_dim=32, hidden_dim=32, num_heads=4)
        v25 = SpatialBoxHeadV25(base, vis_dim=32, text_dim=32, adapter_dim=32, adapter_heads=4, mode="cross_ref")
        self.assertEqual(v25.cross_ref_zeroshot_alpha, 0.0)
        vis = torch.randn(48, 32)
        ctx = torch.randn(12, 32)
        q = torch.randn(5, 32)
        q_raw = torch.randn(5, 32)
        ref = [(torch.randn(16, 32), 4, 4)]

        o_base = base.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw)
        o_cr = v25.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw, ref_vis_patches=ref, ref_ctx_vis=None)
        self.assertTrue(torch.allclose(o_cr["box"], o_base["box"], atol=1e-5))
        self.assertTrue(torch.allclose(o_cr["conf_logit"], o_base["conf_logit"], atol=1e-5))

        # With ref_ctx_vis present, backward flows into cross_ref only (not frozen base_head)
        ref_ctx = torch.randn(9, 32)
        o_cr2 = v25.forward_single(vis, 6, 8, ctx, 3, 4, q, q_raw_tokens=q_raw, ref_vis_patches=ref, ref_ctx_vis=ref_ctx)
        loss = o_cr2["box"].sum() + o_cr2["conf_logit"] + o_cr2["align_logits"].mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in v25.base_head.parameters()))
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in v25.cross_ref.parameters()))

    def test_similarity_map_shapes_and_multi_ref(self) -> None:
        torch.manual_seed(11)
        hp, wp, dim = 10, 14, 64
        scene = torch.randn(hp * wp, dim)
        ref1 = (torch.randn(6 * 6, dim), 6, 6)
        ref2 = (torch.randn(5 * 5, dim), 5, 5)

        res_single = compute_cross_image_similarity_maps(scene, hp, wp, [ref1], topk=3)
        self.assertEqual(tuple(res_single["sim_channels"].shape), (4, hp, wp))
        self.assertEqual(tuple(res_single["center_sim_channels"].shape), (4, hp, wp))
        self.assertEqual(tuple(res_single["spec_sim_map_2d"].shape), (4, hp, wp))
        self.assertEqual(tuple(res_single["spec_sim_stats"].shape), (4,))
        self.assertEqual(tuple(res_single["bg_suppressed_map"].shape), (hp, wp))
        self.assertEqual(tuple(res_single["sim_matrix"].shape), (hp * wp, 36))

        res_multi = compute_cross_image_similarity_maps(scene, hp, wp, [ref1, ref2], topk=3)
        self.assertEqual(tuple(res_multi["sim_channels"].shape), (4, hp, wp))
        self.assertEqual(tuple(res_multi["sim_matrix"].shape), (hp * wp, 36 + 25))

        res_tensor = compute_cross_image_similarity_maps(scene, hp, wp, torch.randn(16, dim))
        self.assertEqual(tuple(res_tensor["sim_channels"].shape), (4, hp, wp))

    def test_embedded_exemplar_localization_and_absent_target_confidence(self) -> None:
        torch.manual_seed(19)
        hp, wp, dim = 12, 16, 64
        bg_vec = torch.randn(1, dim)
        target_vec = torch.randn(1, dim)
        target_vec = target_vec - (target_vec @ bg_vec.T) / (bg_vec @ bg_vec.T) * bg_vec

        scene_grid = bg_vec.expand(hp * wp, dim).clone() + 0.08 * torch.randn(hp * wp, dim)
        scene_grid = scene_grid.view(hp, wp, dim)
        scene_grid[3:6, 8:12] = target_vec + 0.05 * torch.randn(3, 4, dim)
        scene_present = scene_grid.reshape(hp * wp, dim)

        ref_grid = bg_vec.expand(36, dim).clone().view(6, 6, dim) + 0.05 * torch.randn(6, 6, dim)
        ref_grid[1:5, 1:5] = target_vec + 0.05 * torch.randn(4, 4, dim)
        ref_flat = ref_grid.reshape(36, dim)

        sim_pres = compute_cross_image_similarity_maps(scene_present, hp, wp, [(ref_flat, 6, 6)])
        pred_pres = extract_box_from_similarity_map(
            sim_pres["bg_suppressed_map"],
            z_map=sim_pres["center_sim_channels"][3],
            conf_sim_mid=0.30,
            conf_z_mid=2.5,
        )
        gt_box = torch.tensor([3.0 / hp, 8.0 / wp, 6.0 / hp, 12.0 / wp], dtype=torch.float32)
        pred_box = torch.tensor(pred_pres["box"], dtype=torch.float32)
        iou, _ = box_iou_and_giou(pred_box.unsqueeze(0), gt_box.unsqueeze(0))
        self.assertGreaterEqual(float(iou.item()), 0.60)

        scene_absent = bg_vec.expand(hp * wp, dim).clone() + 0.15 * torch.randn(hp * wp, dim)
        sim_abs = compute_cross_image_similarity_maps(scene_absent, hp, wp, [(ref_flat, 6, 6)])
        pred_abs = extract_box_from_similarity_map(
            sim_abs["bg_suppressed_map"],
            z_map=sim_abs["center_sim_channels"][3],
            conf_sim_mid=0.30,
            conf_z_mid=2.5,
        )
        self.assertGreater(pred_pres["confidence"], pred_abs["confidence"] + 0.30)
        self.assertLess(pred_abs["confidence"], 0.50)

    def test_box_coordinate_clamping(self) -> None:
        weird = torch.tensor([
            [-0.3, 1.4, -0.5, 0.2],
            [0.8, 0.9, 0.2, 0.1],
            [0.5, 0.5, 0.5, 0.5],
            [2.0, 2.0, 2.0, 2.0],
        ])
        clamped = clamp_valid_box(weird, min_span=0.005)
        t, l, b, r = clamped.unbind(-1)
        self.assertTrue(bool((t >= 0.0).all() and (l >= 0.0).all()))
        self.assertTrue(bool((b <= 1.0).all() and (r <= 1.0).all()))
        self.assertTrue(bool((b > t).all() and (r > l).all()))

    def test_full_adapter_forward_backward_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(23)
        base = _MiniSpatialBoxHead(vis_dim=48, text_dim=48, hidden_dim=32, num_heads=4)
        v25 = SpatialBoxHeadV25(base, vis_dim=48, text_dim=48, adapter_dim=32, adapter_heads=4, freeze_base=True, mode="full_adapter")

        hp, wp = 8, 10
        hg, wg = 4, 5
        vis = torch.randn(hp * wp, 48)
        ctx = torch.randn(hg * wg, 48)
        q = torch.randn(6, 48)
        ref = [(torch.randn(5 * 5, 48), 5, 5)]

        out = v25.forward_single(vis, hp, wp, ctx, hg, wg, q, ref_vis_patches=ref)
        box = out["box"]
        self.assertEqual(tuple(box.shape), (4,))
        box_vals = box.detach().tolist()
        self.assertTrue(0.0 <= box_vals[0] < box_vals[2] <= 1.0)
        self.assertTrue(0.0 <= box_vals[1] < box_vals[3] <= 1.0)
        self.assertEqual(tuple(out["mask_logits"].shape), (hp, wp))
        self.assertEqual(tuple(out["align_logits"].shape), (hp, wp))
        self.assertEqual(tuple(out["sim_channels"].shape), (4, hp, wp))
        self.assertEqual(out["conf_logit"].ndim, 0)

        loss = box.sum() + out["conf_logit"] + out["mask_logits"].mean() + out["align_logits"].mean()
        loss.backward()

        self.assertTrue(all(p.grad is None for p in v25.base_head.parameters()))
        self.assertTrue(
            any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in v25.adapter.parameters())
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "adapter_v25.pt"
            v25.save_adapter(ckpt, metadata={"step": 100})

            v25_reloaded = SpatialBoxHeadV25(
                base, vis_dim=48, text_dim=48, adapter_dim=32, adapter_heads=4, freeze_base=True, mode="full_adapter"
            )
            meta = v25_reloaded.load_adapter(ckpt)
            self.assertEqual(meta["step"], 100)

            v25.eval()
            v25_reloaded.eval()
            with torch.no_grad():
                o1 = v25.forward_single(vis, hp, wp, ctx, hg, wg, q, ref_vis_patches=ref)
                o2 = v25_reloaded.forward_single(vis, hp, wp, ctx, hg, wg, q, ref_vis_patches=ref)
            self.assertTrue(torch.allclose(o1["box"], o2["box"], atol=1e-6))
            self.assertTrue(torch.allclose(o1["conf_logit"], o2["conf_logit"], atol=1e-6))

    def test_zoom_crop_window_and_mapping(self) -> None:
        img_w, img_h = 1920, 1080
        gt = [0.20, 0.70, 0.23, 0.72]
        crop_px = compute_zoom_crop_window(gt, img_w, img_h, scale=2.5)
        x0, y0, x1, y1 = crop_px
        self.assertTrue(0 <= x0 < x1 <= img_w)
        self.assertTrue(0 <= y0 < y1 <= img_h)

        cw, ch = x1 - x0, y1 - y0
        local_gt = [
            (gt[0] * img_h - y0) / ch,
            (gt[1] * img_w - x0) / cw,
            (gt[2] * img_h - y0) / ch,
            (gt[3] * img_w - x0) / cw,
        ]
        mapped = map_crop_box_to_full(local_gt, crop_px, img_w, img_h)
        for a, b in zip(mapped, gt):
            self.assertAlmostEqual(a, b, places=3)


if __name__ == "__main__":
    unittest.main()
