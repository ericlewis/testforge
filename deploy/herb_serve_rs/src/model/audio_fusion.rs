//! FP32 Temporal Audio & Cross-Modal AV Basis-Router Fusion Bridge (`audio_fusion.py`).

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, ops, Embedding, Linear, Module, VarBuilder};

use crate::model::nn_ops::{
    adaptive_avg_pool2d_chw, interpolate_linear_1d_td, key_pad_to_additive_mask, linear,
    sdpa_dense, LayerNorm, LnLinear,
};

fn sinusoidal_pos_1d(length: usize, dim: usize, device: &Device) -> Result<Tensor> {
    let half = dim / 2;
    let denom = half.saturating_sub(1).max(1) as f64;
    let scale = -(10000.0_f64.ln()) / denom;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push(((i as f64) * scale).exp());
    }
    let mut pe = vec![0.0_f32; length * dim];
    for p in 0..length {
        let row = p * dim;
        for i in 0..half {
            let ang = (p as f64) * freqs[i];
            pe[row + i] = ang.sin() as f32;
            pe[row + half + i] = ang.cos() as f32;
        }
    }
    Ok(Tensor::from_vec(pe, (1, length, dim), device)?)
}

struct TemporalBlock {
    ln1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ln2: LayerNorm,
    ffn_0: Linear,
    ffn_2: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl TemporalBlock {
    fn load(d_model: usize, n_heads: usize, ffn_dim: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = d_model / n_heads;
        Ok(Self {
            ln1: LayerNorm::load(d_model, 1e-5, vb.pp("ln1"))?,
            qkv: linear(d_model, 3 * d_model, vb.pp("qkv"))?,
            proj: linear(d_model, d_model, vb.pp("proj"))?,
            ln2: LayerNorm::load(d_model, 1e-5, vb.pp("ln2"))?,
            ffn_0: linear(d_model, ffn_dim, vb.pp("ffn.0"))?,
            ffn_2: linear(ffn_dim, d_model, vb.pp("ffn.2"))?,
            n_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(&self, x: &Tensor, add_mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, seq, dim) = x.dims3()?;
        let h_in = self.ln1.forward(x)?;
        let qkv = self
            .qkv
            .forward(&h_in)?
            .reshape((b, seq, 3, self.n_heads, self.head_dim))?;
        let q = qkv.i((.., .., 0, .., ..))?.transpose(1, 2)?;
        let k = qkv.i((.., .., 1, .., ..))?.transpose(1, 2)?;
        let v = qkv.i((.., .., 2, .., ..))?.transpose(1, 2)?;
        let out = sdpa_dense(&q, &k, &v, add_mask, self.scale)?;
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, seq, dim))?;
        let x = (x + self.proj.forward(&out)?)?;
        let ffn = self
            .ffn_2
            .forward(&self.ffn_0.forward(&self.ln2.forward(&x)?)?.gelu_erf()?)?;
        Ok((x + ffn)?)
    }
}

pub struct AudioCrossAttnBridge {
    aud_ln: LayerNorm,
    aud_in: Linear,
    blocks: Vec<TemporalBlock>,
    aud_out_ln: LayerNorm,

    wq_o_raw: Linear,
    wq_o_ctx: LnLinear,
    wk_o: Linear,
    wv_o: Linear,
    o_tok_gate: Linear,

    wq_q: LnLinear,
    wk_q: Linear,
    wv_q: Linear,
    q_tok_gate: Linear,

    av_vis_k: Linear,
    av_vis_v: Linear,
    av_a2v_q: Linear,
    av_o_proj: Linear,
    av_gate: f64,

    wout_0: Linear,
    wout_2: Linear,
    q_router_ln: LayerNorm,
    q_router_1: Linear,
    q_router_3: Linear,
    qt_embed: Embedding,

    pub aud_dim: usize,
    pub vis_dim: usize,
    pub text_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_basis: usize,
    pub device: Device,
}

impl AudioCrossAttnBridge {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        aud_dim: usize,
        vis_dim: usize,
        text_dim: usize,
        d_model: usize,
        n_heads: usize,
        n_basis: usize,
        n_layers: usize,
        vb: VarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let aud_ln = LayerNorm::load(aud_dim, 1e-5, vb.pp("aud_ln")).context("audio_fusion.aud_ln")?;
        let aud_in = linear(aud_dim, d_model, vb.pp("aud_in")).context("audio_fusion.aud_in")?;
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(
                TemporalBlock::load(d_model, n_heads, d_model * 2, vb.pp(format!("blocks.{i}")))
                    .with_context(|| format!("audio_fusion.blocks.{i}"))?,
            );
        }
        let aud_out_ln =
            LayerNorm::load(d_model, 1e-5, vb.pp("aud_out_ln")).context("audio_fusion.aud_out_ln")?;

        let wq_o_raw = linear(text_dim, d_model, vb.pp("Wq_o_raw")).context("audio_fusion.Wq_o_raw")?;
        let wq_o_ctx = LnLinear::load(text_dim, d_model, 1e-5, vb.pp("Wq_o_ctx")).context("audio_fusion.Wq_o_ctx")?;
        let wk_o = linear(d_model, d_model, vb.pp("Wk_o")).context("audio_fusion.Wk_o")?;
        let wv_o = linear(d_model, d_model, vb.pp("Wv_o")).context("audio_fusion.Wv_o")?;
        let o_tok_gate = linear(d_model + text_dim, 1, vb.pp("o_tok_gate")).context("audio_fusion.o_tok_gate")?;

        let wq_q = LnLinear::load(text_dim, d_model, 1e-5, vb.pp("Wq_q")).context("audio_fusion.Wq_q")?;
        let wk_q = linear(d_model, d_model, vb.pp("Wk_q")).context("audio_fusion.Wk_q")?;
        let wv_q = linear(d_model, d_model, vb.pp("Wv_q")).context("audio_fusion.Wv_q")?;
        let q_tok_gate = linear(d_model + text_dim, 1, vb.pp("q_tok_gate")).context("audio_fusion.q_tok_gate")?;

        let av_vis_k = linear(vis_dim, d_model, vb.pp("av_vis_k")).context("audio_fusion.av_vis_k")?;
        let av_vis_v = linear(vis_dim, d_model, vb.pp("av_vis_v")).context("audio_fusion.av_vis_v")?;
        let av_a2v_q = linear(d_model, d_model, vb.pp("av_a2v_q")).context("audio_fusion.av_a2v_q")?;
        let av_o_proj = linear(d_model * 2, d_model, vb.pp("av_o_proj")).context("audio_fusion.av_o_proj")?;
        let av_gate: f32 = vb
            .get((), "av_gate")
            .context("audio_fusion.av_gate")?
            .to_dtype(DType::F32)?
            .to_scalar()?;

        let in_wout = d_model * 4 + text_dim;
        let wout_0 = linear(in_wout, 512, vb.pp("Wout.0")).context("audio_fusion.Wout.0")?;
        let wout_2 = linear(512, n_basis, vb.pp("Wout.2")).context("audio_fusion.Wout.2")?;

        let q_router_ln =
            LayerNorm::load(text_dim, 1e-5, vb.pp("q_router.0")).context("audio_fusion.q_router.0")?;
        let q_router_1 =
            linear(text_dim, d_model, vb.pp("q_router.1")).context("audio_fusion.q_router.1")?;
        let q_router_3 =
            linear(d_model, n_basis, vb.pp("q_router.3")).context("audio_fusion.q_router.3")?;
        let qt_embed = embedding(3, n_basis, vb.pp("qt_embed")).context("audio_fusion.qt_embed")?;

        Ok(Self {
            aud_ln,
            aud_in,
            blocks,
            aud_out_ln,
            wq_o_raw,
            wq_o_ctx,
            wk_o,
            wv_o,
            o_tok_gate,
            wq_q,
            wk_q,
            wv_q,
            q_tok_gate,
            av_vis_k,
            av_vis_v,
            av_a2v_q,
            av_o_proj,
            av_gate: av_gate as f64,
            wout_0,
            wout_2,
            q_router_ln,
            q_router_1,
            q_router_3,
            qt_embed,
            aud_dim,
            vis_dim,
            text_dim,
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            n_basis,
            device: device.clone(),
        })
    }

    fn mha(
        &self,
        q_in: &Tensor,
        k_in: &Tensor,
        v_in: &Tensor,
        add_mask: Option<&Tensor>,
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
        let out = sdpa_dense(&q, &k, &v, add_mask, scale)?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape((b, lq, d))?)
    }

    fn pool_vis_grid(&self, patches: &Tensor, hp: usize, wp: usize) -> Result<Tensor> {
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
        let grid = flat
            .reshape((hp_i, wp_i, self.vis_dim))?
            .permute((2, 0, 1))?
            .contiguous()?;
        let p4 = adaptive_avg_pool2d_chw(&grid, 4, 4)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((16, self.vis_dim))?;
        let p8 = adaptive_avg_pool2d_chw(&grid, 8, 8)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((64, self.vis_dim))?;
        Ok(Tensor::cat(&[p4, p8], 0)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        aud_seqs: &[Option<&Tensor>],
        q_only_vecs: &Tensor,     // [B, text_dim] F32
        o_raws: &Tensor,          // [B, max_k, text_dim] F32
        opt_mask: &Tensor,        // [B, max_k] F32
        q_types: &[usize],
        o_ctx: &Tensor,           // [B, max_k, text_dim] F32
        q_ctx: Option<&Tensor>,   // [B, text_dim] F32
        q_seq_h: Option<&Tensor>, // [B, Lq, text_dim] F32
        q_seq_mask: Option<&[Vec<bool>]>,
        o_seq_emb: Option<&Tensor>, // [B, max_k, Lo, text_dim] F32
        o_seq_mask: Option<&[Vec<Vec<bool>>]>,
        vis_grids: Option<&[Option<&[(Tensor, usize, usize)]>]>,
    ) -> Result<Tensor> {
        let (bsz, max_k, _) = o_raws.dims3()?;
        let mut active_idxs: Vec<usize> = Vec::new();
        let mut packed_a: Vec<Tensor> = Vec::new();

        for (b_idx, a_opt) in aud_seqs.iter().enumerate() {
            let Some(a_seq) = a_opt else { continue };
            let t_len = a_seq.dim(0)?;
            if t_len == 0 {
                continue;
            }
            let mut af = a_seq.to_dtype(DType::F32)?;
            if t_len > 256 {
                af = interpolate_linear_1d_td(&af, 256)?;
            }
            active_idxs.push(b_idx);
            packed_a.push(af);
        }

        if active_idxs.is_empty() {
            return Ok(Tensor::zeros((bsz, max_k), DType::F32, &self.device)?);
        }

        let n_act = active_idxs.len();
        let max_ta = packed_a.iter().map(|a| a.dim(0).unwrap_or(0)).max().unwrap_or(1).max(1);
        let mut a_rows = Vec::with_capacity(n_act);
        let mut a_valid_lens = Vec::with_capacity(n_act);
        for ap in packed_a {
            let tj = ap.dim(0)?;
            a_valid_lens.push(tj);
            if tj < max_ta {
                let pad = Tensor::zeros((max_ta - tj, self.aud_dim), DType::F32, &self.device)?;
                a_rows.push(Tensor::cat(&[ap, pad], 0)?);
            } else {
                a_rows.push(ap);
            }
        }
        let a_pad = Tensor::stack(&a_rows, 0)?; // [n_act, max_ta, aud_dim]
        let a_add_mask = key_pad_to_additive_mask(&a_valid_lens, max_ta, &self.device)?;

        let act_u32: Vec<u32> = active_idxs.iter().map(|&i| i as u32).collect();
        let act_t = Tensor::from_vec(act_u32, n_act, &self.device)?;
        let qc = q_only_vecs.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
        let q_route_in = match q_ctx {
            Some(qctx_all) => {
                let qctx_sub = qctx_all.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
                ((&qc + qctx_sub)? * 0.5)?
            }
            None => qc.clone(),
        };
        let oraw = o_raws.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
        let octx = o_ctx.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
        let om = opt_mask.index_select(&act_t, 0)?;
        let qt_u32: Vec<u32> = active_idxs.iter().map(|&i| q_types[i].min(2) as u32).collect();
        let qt_t = Tensor::from_vec(qt_u32, n_act, &self.device)?;

        let pe = sinusoidal_pos_1d(max_ta, self.d_model, &self.device)?;
        let mut a_h = self
            .aud_in
            .forward(&self.aud_ln.forward(&a_pad)?)?
            .broadcast_add(&pe)?;
        for blk in &self.blocks {
            a_h = blk.forward(&a_h, a_add_mask.as_ref())?;
        }
        a_h = self.aud_out_ln.forward(&a_h)?;

        let k_o = self.wk_o.forward(&a_h)?;
        let v_o = self.wv_o.forward(&a_h)?;
        let k_q = self.wk_q.forward(&a_h)?;
        let v_q = self.wv_q.forward(&a_h)?;

        // Option raw-token -> audio cross-attention
        let ctx_o_raw = if let (Some(o_seq_all), Some(o_sm_all)) = (o_seq_emb, o_seq_mask) {
            let o_seq = o_seq_all.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
            let lo = o_seq.dim(2)?;
            let o_flat = o_seq.reshape((n_act, max_k * lo, self.text_dim))?;
            let ctx_o_tok = self
                .mha(&self.wq_o_raw.forward(&o_flat)?, &k_o, &v_o, a_add_mask.as_ref())?
                .reshape((n_act, max_k, lo, self.d_model))?;
            let o_cat = Tensor::cat(&[&ctx_o_tok, &o_seq], D::Minus1)?;
            let o_g = self.o_tok_gate.forward(&o_cat)?.squeeze(D::Minus1)?;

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
            ctx_o_tok.broadcast_mul(&w_o)?.sum(2)?
        } else {
            self.mha(&self.wq_o_raw.forward(&oraw)?, &k_o, &v_o, a_add_mask.as_ref())?
        };

        // Option contextual UltraBERT -> audio cross-attention
        let ctx_o_ctx = self.mha(&self.wq_o_ctx.forward(&octx)?, &k_o, &v_o, a_add_mask.as_ref())?;

        // Question tokens -> audio cross-attention
        let ctx_q = if let (Some(q_seq_all), Some(q_sm_all)) = (q_seq_h, q_seq_mask) {
            let q_seq = q_seq_all.index_select(&act_t, 0)?.to_dtype(DType::F32)?;
            let lq = q_seq.dim(1)?;
            let ctx_q_tok =
                self.mha(&self.wq_q.forward(&q_seq)?, &k_q, &v_q, a_add_mask.as_ref())?;
            let q_cat = Tensor::cat(&[&ctx_q_tok, &q_seq], D::Minus1)?;
            let q_g = self.q_tok_gate.forward(&q_cat)?.squeeze(D::Minus1)?;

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
            ctx_q_tok
                .broadcast_mul(&w_q)?
                .sum_keepdim(1)?
                .broadcast_as((n_act, max_k, self.d_model))?
                .contiguous()?
        } else {
            let q1 = self.wq_q.forward(&qc)?.unsqueeze(1)?;
            self.mha(&q1, &k_q, &v_q, a_add_mask.as_ref())?
                .broadcast_as((n_act, max_k, self.d_model))?
                .contiguous()?
        };

        // Optional direct Joint Audio x Vision cross-modal grounding
        let av_ctx = if let Some(vg_all) = vis_grids {
            let mut av_local_idxs: Vec<usize> = Vec::new();
            let mut packed_v: Vec<Tensor> = Vec::new();
            for (loc_j, &orig_b) in active_idxs.iter().enumerate() {
                if let Some(Some(imgs)) = vg_all.get(orig_b) {
                    if imgs.is_empty() {
                        continue;
                    }
                    let mut v_parts = Vec::with_capacity(imgs.len());
                    for (p, hp, wp) in *imgs {
                        v_parts.push(self.pool_vis_grid(p, *hp, *wp)?);
                    }
                    if !v_parts.is_empty() {
                        av_local_idxs.push(loc_j);
                        packed_v.push(Tensor::cat(&v_parts, 0)?);
                    }
                }
            }
            if av_local_idxs.is_empty() {
                Tensor::zeros((n_act, max_k, self.d_model), DType::F32, &self.device)?
            } else {
                let n_av = av_local_idxs.len();
                let max_v = packed_v.iter().map(|v| v.dim(0).unwrap_or(0)).max().unwrap_or(1).max(1);
                let mut v_rows = Vec::with_capacity(n_av);
                let mut v_lens = Vec::with_capacity(n_av);
                for vp in packed_v {
                    let nv = vp.dim(0)?;
                    v_lens.push(nv);
                    if nv < max_v {
                        let pad = Tensor::zeros((max_v - nv, self.vis_dim), DType::F32, &self.device)?;
                        v_rows.push(Tensor::cat(&[vp, pad], 0)?);
                    } else {
                        v_rows.push(vp);
                    }
                }
                let v_pad = Tensor::stack(&v_rows, 0)?;
                let v_add_mask = key_pad_to_additive_mask(&v_lens, max_v, &self.device)?;

                let loc_u32: Vec<u32> = av_local_idxs.iter().map(|&i| i as u32).collect();
                let loc_t = Tensor::from_vec(loc_u32, n_av, &self.device)?;
                let a_sub = a_h.index_select(&loc_t, 0)?;
                let a_sub_lens: Vec<usize> = av_local_idxs.iter().map(|&i| a_valid_lens[i]).collect();
                let ak_sub_mask = key_pad_to_additive_mask(&a_sub_lens, max_ta, &self.device)?;
                let octx_sub = octx.index_select(&loc_t, 0)?;
                let ctx_o_ctx_sub = ctx_o_ctx.index_select(&loc_t, 0)?;

                let vk = self.av_vis_k.forward(&v_pad)?;
                let vv = self.av_vis_v.forward(&v_pad)?;
                let a2v = self.mha(&self.av_a2v_q.forward(&a_sub)?, &vk, &vv, v_add_mask.as_ref())?;
                let av_seq = self.av_o_proj.forward(&Tensor::cat(&[&a_sub, &a2v], D::Minus1)?)?;
                let o_q = self.wq_o_ctx.forward(&octx_sub)?;
                let av_match = self.mha(&o_q, &av_seq, &av_seq, ak_sub_mask.as_ref())?;
                let av_vis_o = self.mha(&o_q, &vk, &vv, v_add_mask.as_ref())?;
                let av_out = ((av_match + av_vis_o.broadcast_mul(&ctx_o_ctx_sub)?)? * self.av_gate)?;

                if n_av == n_act {
                    av_out
                } else {
                    let mut rows = Vec::with_capacity(n_act);
                    let mut pos = 0usize;
                    for j in 0..n_act {
                        if pos < n_av && av_local_idxs[pos] == j {
                            rows.push(av_out.i(pos)?);
                            pos += 1;
                        } else {
                            rows.push(Tensor::zeros((max_k, self.d_model), DType::F32, &self.device)?);
                        }
                    }
                    Tensor::stack(&rows, 0)?
                }
            }
        } else {
            Tensor::zeros((n_act, max_k, self.d_model), DType::F32, &self.device)?
        };

        let wout_in = Tensor::cat(&[&ctx_o_raw, &ctx_o_ctx, &ctx_q, &av_ctx, &octx], D::Minus1)?;
        let basis = self.wout_2.forward(&self.wout_0.forward(&wout_in)?.gelu_erf()?)?;

        let q_r = self.q_router_3.forward(
            &self
                .q_router_1
                .forward(&self.q_router_ln.forward(&q_route_in)?)?
                .gelu_erf()?,
        )?;
        let route = (q_r + self.qt_embed.forward(&qt_t)?)?.unsqueeze(1)?;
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
