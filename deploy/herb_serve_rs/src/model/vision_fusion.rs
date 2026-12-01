//! FP32 Multi-Scale No-LayerNorm Vision Basis-Router Fusion Bridge (`vision_fusion.py`).

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, ops, Embedding, Linear, Module, VarBuilder};

use crate::model::nn_ops::{
    adaptive_avg_pool2d_chw, key_pad_to_additive_mask, linear, sdpa_dense, LayerNorm, LnLinear,
};

pub struct VisionCrossAttnBridge {
    wq_o: Linear,
    wk_o: Linear,
    wv_o: Linear,
    wq_q: LnLinear,
    wk_q: Linear,
    wv_q: Linear,
    img_idx_k: Embedding,
    wout_0: Linear,
    wout_2: Linear,
    q_router_ln: LayerNorm,
    q_router_1: Linear,
    q_router_3: Linear,
    qt_embed: Embedding,

    // Optional tok_attn parameters (true in Herb-Omni v2.1)
    o_tok_gate: Option<Linear>,
    q_tok_gate: Option<Linear>,
    q_tok_match_0: Option<Linear>,
    q_tok_match_2: Option<Linear>,

    pub vis_dim: usize,
    pub text_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_basis: usize,
    pub use_pyr80: bool,
    pub max_images: usize,
    pub tok_attn: bool,
    pub device: Device,
}

impl VisionCrossAttnBridge {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vis_dim: usize,
        text_dim: usize,
        d_model: usize,
        n_heads: usize,
        n_basis: usize,
        use_pyr80: bool,
        tok_attn: bool,
        vb: VarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let max_images = 8usize;
        let wq_o = linear(text_dim, d_model, vb.pp("Wq_o")).context("vision_fusion.Wq_o")?;
        let wk_o = linear(vis_dim, d_model, vb.pp("Wk_o")).context("vision_fusion.Wk_o")?;
        let wv_o = linear(vis_dim, d_model, vb.pp("Wv_o")).context("vision_fusion.Wv_o")?;
        let wq_q = LnLinear::load(text_dim, d_model, 1e-5, vb.pp("Wq_q")).context("vision_fusion.Wq_q")?;
        let wk_q = linear(vis_dim, d_model, vb.pp("Wk_q")).context("vision_fusion.Wk_q")?;
        let wv_q = linear(vis_dim, d_model, vb.pp("Wv_q")).context("vision_fusion.Wv_q")?;
        let img_idx_k = embedding(max_images, d_model, vb.pp("img_idx_k"))
            .context("vision_fusion.img_idx_k")?;

        let wout_0 = linear(d_model * 2 + text_dim, 512, vb.pp("Wout.0"))
            .context("vision_fusion.Wout.0")?;
        let wout_2 = linear(512, n_basis, vb.pp("Wout.2")).context("vision_fusion.Wout.2")?;

        let q_router_ln =
            LayerNorm::load(text_dim, 1e-5, vb.pp("q_router.0")).context("vision_fusion.q_router.0")?;
        let q_router_1 =
            linear(text_dim, d_model, vb.pp("q_router.1")).context("vision_fusion.q_router.1")?;
        let q_router_3 =
            linear(d_model, n_basis, vb.pp("q_router.3")).context("vision_fusion.q_router.3")?;
        let qt_embed = embedding(3, n_basis, vb.pp("qt_embed")).context("vision_fusion.qt_embed")?;

        let (o_tok_gate, q_tok_gate, q_tok_match_0, q_tok_match_2) = if tok_attn {
            (
                Some(linear(d_model + text_dim, 1, vb.pp("o_tok_gate")).context("vision_fusion.o_tok_gate")?),
                Some(linear(d_model + text_dim, 1, vb.pp("q_tok_gate")).context("vision_fusion.q_tok_gate")?),
                Some(linear(d_model + text_dim, d_model, vb.pp("q_tok_match.0")).context("vision_fusion.q_tok_match.0")?),
                Some(linear(d_model, d_model, vb.pp("q_tok_match.2")).context("vision_fusion.q_tok_match.2")?),
            )
        } else {
            (None, None, None, None)
        };

        Ok(Self {
            wq_o,
            wk_o,
            wv_o,
            wq_q,
            wk_q,
            wv_q,
            img_idx_k,
            wout_0,
            wout_2,
            q_router_ln,
            q_router_1,
            q_router_3,
            qt_embed,
            o_tok_gate,
            q_tok_gate,
            q_tok_match_0,
            q_tok_match_2,
            vis_dim,
            text_dim,
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            n_basis,
            use_pyr80,
            max_images,
            tok_attn,
            device: device.clone(),
        })
    }

    fn mha(
        &self,
        q_in: &Tensor,
        k_in: &Tensor,
        v_in: &Tensor,
        additive_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, lq, d) = q_in.dims3()?;
        let lv = k_in.dim(1)?;
        let q = q_in
            .reshape((b, lq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k_in
            .reshape((b, lv, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v_in
            .reshape((b, lv, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let out = sdpa_dense(&q, &k, &v, additive_mask, scale)?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape((b, lq, d))?)
    }

    /// Pool single image raw SigLIP2 grid `[N, vis_dim]` (hp, wp) -> `[80, vis_dim]` (4x4 + 8x8) in FP32 (ZERO LayerNorm!).
    pub fn pool_single_image(&self, patches: &Tensor, hp: usize, wp: usize) -> Result<Tensor> {
        let hp_i = hp.max(1);
        let wp_i = wp.max(1);
        let need = hp_i * wp_i;
        let n_tok = patches.dim(0)?.min(need);
        let flat = if n_tok < need {
            let head = patches.narrow(0, 0, n_tok)?.to_dtype(DType::F32)?;
            let pad = Tensor::zeros((need - n_tok, self.vis_dim), DType::F32, &self.device)?;
            Tensor::cat(&[head, pad], 0)?
        } else {
            patches.narrow(0, 0, need)?.to_dtype(DType::F32)?
        };
        // [hp, wp, C] -> [C, hp, wp]
        let grid = flat
            .reshape((hp_i, wp_i, self.vis_dim))?
            .permute((2, 0, 1))?
            .contiguous()?;
        let p4 = adaptive_avg_pool2d_chw(&grid, 4, 4)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((16, self.vis_dim))?;
        if !self.use_pyr80 {
            return Ok(p4);
        }
        let p8 = adaptive_avg_pool2d_chw(&grid, 8, 8)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((64, self.vis_dim))?;
        Ok(Tensor::cat(&[p4, p8], 0)?)
    }

    /// Compute FP32 visual logit residuals `[B, max_k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        vis_grids: &[Option<&[(Tensor, usize, usize)]>],
        q_only_vecs: &Tensor,       // [B, text_dim] F32
        o_raws: &Tensor,            // [B, max_k, text_dim] F32
        opt_mask: &Tensor,          // [B, max_k] F32 (1.0 valid, 0.0 padded)
        q_types: &[usize],          // len B
        q_seq_h: Option<&Tensor>,   // [B, Lq, text_dim] F32
        q_seq_mask: Option<&[Vec<bool>]>,
        o_seq_emb: Option<&Tensor>, // [B, max_k, Lo, text_dim] F32
        o_seq_mask: Option<&[Vec<Vec<bool>>]>,
    ) -> Result<Tensor> {
        self.forward_with_pooled(
            vis_grids,
            None,
            q_only_vecs,
            o_raws,
            opt_mask,
            q_types,
            q_seq_h,
            q_seq_mask,
            o_seq_emb,
            o_seq_mask,
        )
    }

    /// Compute FP32 visual logit residuals `[B, max_k]`, reusing pre-pooled `vis_pooled`
    /// grids from `MediaContext` when available (avoiding per-question CPU pooling + H2D copies).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_pooled(
        &self,
        vis_grids: &[Option<&[(Tensor, usize, usize)]>],
        vis_pooled: Option<&[Option<&[Tensor]>]>,
        q_only_vecs: &Tensor,       // [B, text_dim] F32
        o_raws: &Tensor,            // [B, max_k, text_dim] F32
        opt_mask: &Tensor,          // [B, max_k] F32 (1.0 valid, 0.0 padded)
        q_types: &[usize],          // len B
        q_seq_h: Option<&Tensor>,   // [B, Lq, text_dim] F32
        q_seq_mask: Option<&[Vec<bool>]>,
        o_seq_emb: Option<&Tensor>, // [B, max_k, Lo, text_dim] F32
        o_seq_mask: Option<&[Vec<Vec<bool>>]>,
    ) -> Result<Tensor> {
        let (bsz, max_k, _) = o_raws.dims3()?;
        let mut active_idxs: Vec<usize> = Vec::new();
        let mut packed_v: Vec<Tensor> = Vec::new();
        let mut packed_im: Vec<Vec<u32>> = Vec::new();

        for (b_idx, imgs_opt) in vis_grids.iter().enumerate() {
            let Some(imgs) = imgs_opt else { continue };
            if imgs.is_empty() {
                continue;
            }
            let cached_pooled = vis_pooled
                .and_then(|vp| vp.get(b_idx).copied().flatten())
                .filter(|p| p.len() == imgs.len());
            let mut v_parts = Vec::with_capacity(imgs.len());
            let mut i_parts: Vec<u32> = Vec::new();
            for (img_m, (patches, hp, wp)) in imgs.iter().enumerate() {
                let pooled = if let Some(cp) = cached_pooled {
                    cp[img_m].clone()
                } else {
                    self.pool_single_image(patches, *hp, *wp)?
                };
                let n_p = pooled.dim(0)?;
                let im_id = img_m.min(self.max_images - 1) as u32;
                i_parts.resize(i_parts.len() + n_p, im_id);
                v_parts.push(pooled);
            }
            if !v_parts.is_empty() {
                active_idxs.push(b_idx);
                packed_v.push(Tensor::cat(&v_parts, 0)?);
                packed_im.push(i_parts);
            }
        }

        if active_idxs.is_empty() {
            return Ok(Tensor::zeros((bsz, max_k), DType::F32, &self.device)?);
        }

        let n_act = active_idxs.len();
        let max_v = packed_v.iter().map(|v| v.dim(0).unwrap_or(0)).max().unwrap_or(1).max(1);
        let mut v_rows = Vec::with_capacity(n_act);
        let mut im_flat = Vec::with_capacity(n_act * max_v);
        let mut valid_lens = Vec::with_capacity(n_act);

        for (vp, ip) in packed_v.into_iter().zip(packed_im.into_iter()) {
            let nj = vp.dim(0)?;
            valid_lens.push(nj);
            if nj < max_v {
                let pad = Tensor::zeros((max_v - nj, self.vis_dim), DType::F32, &self.device)?;
                v_rows.push(Tensor::cat(&[vp, pad], 0)?);
            } else {
                v_rows.push(vp);
            }
            im_flat.extend_from_slice(&ip);
            if nj < max_v {
                im_flat.resize(im_flat.len() + (max_v - nj), 0u32);
            }
        }

        let v_pad = Tensor::stack(&v_rows, 0)?; // [n_act, max_v, vis_dim]
        let im_pad = Tensor::from_vec(im_flat, (n_act, max_v), &self.device)?;
        let v_add_mask = key_pad_to_additive_mask(&valid_lens, max_v, &self.device)?;

        let act_u32: Vec<u32> = active_idxs.iter().map(|&i| i as u32).collect();
        let act_t = Tensor::from_vec(act_u32, n_act, &self.device)?;
        let qc = q_only_vecs.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
        let oraw = o_raws.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
        let om = opt_mask.index_select(&act_t, 0)?;
        let qt_u32: Vec<u32> = active_idxs.iter().map(|&i| q_types[i].min(2) as u32).collect();
        let qt_t = Tensor::from_vec(qt_u32, n_act, &self.device)?;

        let im_bias = self.img_idx_k.forward(&im_pad)?;
        let k_o = (self.wk_o.forward(&v_pad)? + &im_bias)?;
        let v_o = self.wv_o.forward(&v_pad)?;
        let k_q = (self.wk_q.forward(&v_pad)? + &im_bias)?;
        let v_q = self.wv_q.forward(&v_pad)?;

        let (ctx_o, oraw_eff) = if let (true, Some(o_gate), Some(o_seq_all), Some(o_sm_all)) =
            (self.tok_attn, &self.o_tok_gate, o_seq_emb, o_seq_mask)
        {
            let o_seq = o_seq_all.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
            let lo = o_seq.dim(2)?;
            let o_flat = o_seq.reshape((n_act, max_k * lo, self.text_dim))?;
            let ctx_o_tok = self
                .mha(&self.wq_o.forward(&o_flat)?, &k_o, &v_o, v_add_mask.as_ref())?
                .reshape((n_act, max_k, lo, self.d_model))?;
            let o_cat = Tensor::cat(&[&ctx_o_tok, &o_seq], D::Minus1)?;
            let o_g = o_gate.forward(&o_cat)?.squeeze(D::Minus1)?; // [n_act, max_k, lo]

            // Build safe mask where index 0 is always unmasked
            let mut m_vals = vec![-1e9_f32; n_act * max_k * lo];
            for (loc, &orig_b) in active_idxs.iter().enumerate() {
                for k_i in 0..max_k {
                    m_vals[(loc * max_k + k_i) * lo] = 0.0;
                    if let Some(row_m) = o_sm_all[orig_b].get(k_i) {
                        for (t, &valid) in row_m.iter().enumerate().take(lo) {
                            if valid {
                                m_vals[(loc * max_k + k_i) * lo + t] = 0.0;
                            }
                        }
                    }
                }
            }
            let mask_t = Tensor::from_vec(m_vals, (n_act, max_k, lo), &self.device)?;
            let w_o = ops::softmax_last_dim(&(o_g + mask_t)?)?.unsqueeze(D::Minus1)?;
            let ctx_o = ctx_o_tok.broadcast_mul(&w_o)?.sum(2)?;
            let oraw_eff = o_seq.broadcast_mul(&w_o)?.sum(2)?;
            (ctx_o, oraw_eff)
        } else {
            let ctx_o = self.mha(&self.wq_o.forward(&oraw)?, &k_o, &v_o, v_add_mask.as_ref())?;
            (ctx_o, oraw)
        };

        let ctx_q = if let (
            true,
            Some(q_gate),
            Some(qm0),
            Some(qm2),
            Some(q_seq_all),
            Some(q_sm_all),
        ) = (
            self.tok_attn,
            &self.q_tok_gate,
            &self.q_tok_match_0,
            &self.q_tok_match_2,
            q_seq_h,
            q_seq_mask,
        ) {
            let q_seq = q_seq_all.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
            let lq = q_seq.dim(1)?;
            let ctx_q_tok =
                self.mha(&self.wq_q.forward(&q_seq)?, &k_q, &v_q, v_add_mask.as_ref())?;
            let q_cat = Tensor::cat(&[&ctx_q_tok, &q_seq], D::Minus1)?;
            let q_match = qm2.forward(&qm0.forward(&q_cat)?.gelu_erf()?)?;
            let q_fuse_tok = (&ctx_q_tok + q_match)?;
            let q_g = q_gate.forward(&q_cat)?.squeeze(D::Minus1)?; // [n_act, lq]

            let mut qm_vals = vec![-1e9_f32; n_act * lq];
            for (loc, &orig_b) in active_idxs.iter().enumerate() {
                qm_vals[loc * lq] = 0.0;
                for (t, &valid) in q_sm_all[orig_b].iter().enumerate().take(lq) {
                    if valid {
                        qm_vals[loc * lq + t] = 0.0;
                    }
                }
            }
            let qmask_t = Tensor::from_vec(qm_vals, (n_act, lq), &self.device)?;
            let w_q = ops::softmax_last_dim(&(q_g + qmask_t)?)?.unsqueeze(D::Minus1)?;
            q_fuse_tok
                .broadcast_mul(&w_q)?
                .sum_keepdim(1)?
                .broadcast_as((n_act, max_k, self.d_model))?
                .contiguous()?
        } else {
            let q1 = self.wq_q.forward(&qc)?.unsqueeze(1)?;
            self.mha(&q1, &k_q, &v_q, v_add_mask.as_ref())?
                .broadcast_as((n_act, max_k, self.d_model))?
                .contiguous()?
        };

        let wout_in = Tensor::cat(&[&ctx_o, &ctx_q, &oraw_eff], D::Minus1)?;
        let basis = self.wout_2.forward(&self.wout_0.forward(&wout_in)?.gelu_erf()?)?; // [n_act, max_k, n_basis]

        let q_r = self
            .q_router_3
            .forward(&self.q_router_1.forward(&self.q_router_ln.forward(&qc)?)?.gelu_erf()?)?;
        let route = (q_r + self.qt_embed.forward(&qt_t)?)?.unsqueeze(1)?; // [n_act, 1, n_basis]
        let inv_sqrt_b = 1.0 / (self.n_basis as f64).sqrt();
        let deltas_act = (basis.broadcast_mul(&route)?.sum(D::Minus1)? * inv_sqrt_b)?;
        let deltas_act = deltas_act.broadcast_mul(&om)?;

        if n_act == bsz {
            return Ok(deltas_act);
        }

        let mut rows = Vec::with_capacity(bsz);
        let mut act_pos = 0usize;
        for b in 0..bsz {
            if act_pos < n_act && active_idxs[act_pos] == b {
                rows.push(deltas_act.i(act_pos)?);
                act_pos += 1;
            } else {
                rows.push(Tensor::zeros(max_k, DType::F32, &self.device)?);
            }
        }
        Ok(Tensor::stack(&rows, 0)?)
    }
}
