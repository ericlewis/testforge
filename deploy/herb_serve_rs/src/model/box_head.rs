//! FP32 Native 2D Dense-Mask SpatialBoxHead v2 (`spatial_box_head.py`).

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{ops, Linear, Module, VarBuilder};

use crate::model::nn_ops::{
    interpolate_bilinear_2d_chw, l2_normalize_last_dim, linear, linear_no_bias, sdpa_dense,
    GroupNorm, LayerNorm, LnLinear,
};

#[derive(Debug, Clone)]
pub struct BoxPrediction {
    pub top: f64,
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
    pub confidence: f64,
    pub input_tokens: usize,
}

/// Exact PyTorch `nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)`.
struct PyTorchMha {
    w_q: Tensor, // [D, D]
    w_k: Tensor, // [D, D]
    w_v: Tensor, // [D, D]
    b_q: Tensor, // [D]
    b_k: Tensor, // [D]
    b_v: Tensor, // [D]
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl PyTorchMha {
    fn load(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let in_w = vb.get((3 * dim, dim), "in_proj_weight")?;
        let in_b = vb.get(3 * dim, "in_proj_bias")?;
        let w_q = in_w.narrow(0, 0, dim)?.t()?.contiguous()?;
        let w_k = in_w.narrow(0, dim, dim)?.t()?.contiguous()?;
        let w_v = in_w.narrow(0, 2 * dim, dim)?.t()?.contiguous()?;
        let b_q = in_b.narrow(0, 0, dim)?;
        let b_k = in_b.narrow(0, dim, dim)?;
        let b_v = in_b.narrow(0, 2 * dim, dim)?;
        let out_proj = linear(dim, dim, vb.pp("out_proj"))?;
        let head_dim = dim / num_heads;
        Ok(Self {
            w_q,
            w_k,
            w_v,
            b_q,
            b_k,
            b_v,
            out_proj,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(&self, q_in: &Tensor, k_in: &Tensor, v_in: &Tensor) -> Result<Tensor> {
        let (b, lq, d) = q_in.dims3()?;
        let lk = k_in.dim(1)?;
        let q = q_in
            .reshape((b * lq, d))?
            .matmul(&self.w_q)?
            .broadcast_add(&self.b_q)?
            .reshape((b, lq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k_in
            .reshape((b * lk, d))?
            .matmul(&self.w_k)?
            .broadcast_add(&self.b_k)?
            .reshape((b, lk, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v_in
            .reshape((b * lk, d))?
            .matmul(&self.w_v)?
            .broadcast_add(&self.b_v)?
            .reshape((b, lk, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let attn = sdpa_dense(&q, &k, &v, None, self.scale)?;
        let out = attn.transpose(1, 2)?.contiguous()?.reshape((b, lq, d))?;
        Ok(self.out_proj.forward(&out)?)
    }
}

struct FfnBlock {
    ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl FfnBlock {
    fn load(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln: LayerNorm::load(dim, 1e-5, vb.pp("0"))?,
            fc1: linear(dim, dim * 2, vb.pp("1"))?,
            fc2: linear(dim * 2, dim, vb.pp("3"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self
            .fc2
            .forward(&self.fc1.forward(&self.ln.forward(x)?)?.gelu_erf()?)?)
    }
}

struct SepConv2dBlock {
    dw_w: Tensor,  // [D, 1, 3, 3]
    dw_b: Tensor,  // [1, D, 1, 1]
    gn: GroupNorm, // GroupNorm(8, D)
    pw1_w: Tensor, // [2D, D, 1, 1]
    pw1_b: Tensor, // [1, 2D, 1, 1]
    pw2_w: Tensor, // [D, 2D, 1, 1]
    pw2_b: Tensor, // [1, D, 1, 1]
    dim: usize,
    dilation: usize,
}

impl SepConv2dBlock {
    fn load(dim: usize, dilation: usize, vb: VarBuilder) -> Result<Self> {
        let dw_w = vb.get((dim, 1, 3, 3), "dw.weight")?;
        let dw_b = vb.get(dim, "dw.bias")?.reshape((1, dim, 1, 1))?;
        let gn = GroupNorm::load(8, dim, 1e-5, vb.pp("gn"))?;
        let pw1_w = vb.get((dim * 2, dim, 1, 1), "pw1.weight")?;
        let pw1_b = vb.get(dim * 2, "pw1.bias")?.reshape((1, dim * 2, 1, 1))?;
        let pw2_w = vb.get((dim, dim * 2, 1, 1), "pw2.weight")?;
        let pw2_b = vb.get(dim, "pw2.bias")?.reshape((1, dim, 1, 1))?;
        Ok(Self {
            dw_w,
            dw_b,
            gn,
            pw1_w,
            pw1_b,
            pw2_w,
            pw2_b,
            dim,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = x
            .conv2d(&self.dw_w, self.dilation, 1, self.dilation, self.dim)?
            .broadcast_add(&self.dw_b)?;
        let h = self.gn.forward(&h)?;
        let h = h
            .conv2d(&self.pw1_w, 0, 1, 1, 1)?
            .broadcast_add(&self.pw1_b)?
            .gelu_erf()?;
        let h = h
            .conv2d(&self.pw2_w, 0, 1, 1, 1)?
            .broadcast_add(&self.pw2_b)?;
        Ok((x + h)?)
    }
}

struct EdgeHead {
    ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl EdgeHead {
    fn load(in_dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln: LayerNorm::load(in_dim, 1e-5, vb.pp("0"))?,
            fc1: linear(in_dim, hidden_dim, vb.pp("1"))?,
            fc2: linear(hidden_dim, 4, vb.pp("3"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self
            .fc2
            .forward(&self.fc1.forward(&self.ln.forward(x)?)?.gelu_erf()?)?)
    }
}

pub struct SpatialBoxHead {
    vis_proj: LnLinear,
    vis_raw_proj: Linear,
    mag_proj: Linear,
    ctx_proj: LnLinear,
    q_proj: LnLinear,
    q_raw_proj: LnLinear,
    coord_0: Linear,
    coord_2: Linear,

    align_v: Linear,
    align_q: Linear,
    align_bias: f64,

    xattn1: PyTorchMha,
    xnorm1: LayerNorm,
    xffn1: FfnBlock,

    v_sattn: PyTorchMha,
    v_snorm: LayerNorm,
    v_sffn: FfnBlock,

    xattn2: PyTorchMha,
    xnorm2: LayerNorm,
    xffn2: FfnBlock,

    q_film: Linear,
    conv1: SepConv2dBlock,
    conv2: SepConv2dBlock,

    mask_c0_w: Tensor,
    mask_c0_b: Tensor,
    mask_gn: GroupNorm,
    mask_c3_w: Tensor,
    mask_c3_b: Tensor,

    y_head: EdgeHead,
    x_head: EdgeHead,

    conf_ln: LayerNorm,
    conf_fc1: Linear,
    conf_fc2: Linear,

    pub hidden_dim: usize,
    pub device: Device,
}

impl SpatialBoxHead {
    pub fn load(
        vis_dim: usize,
        text_dim: usize,
        hidden_dim: usize,
        num_heads: usize,
        vb: VarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let vis_proj = LnLinear::load(vis_dim, hidden_dim, 1e-5, vb.pp("vis_proj"))
            .context("box_head.vis_proj")?;
        let vis_raw_proj = linear_no_bias(vis_dim, hidden_dim, vb.pp("vis_raw_proj"))
            .context("box_head.vis_raw_proj")?;
        let mag_proj = linear(1, hidden_dim, vb.pp("mag_proj")).context("box_head.mag_proj")?;
        let ctx_proj = LnLinear::load(text_dim, hidden_dim, 1e-5, vb.pp("ctx_proj"))
            .context("box_head.ctx_proj")?;
        let q_proj = LnLinear::load(text_dim, hidden_dim, 1e-5, vb.pp("q_proj"))
            .context("box_head.q_proj")?;
        let q_raw_proj = LnLinear::load(text_dim, hidden_dim, 1e-5, vb.pp("q_raw_proj"))
            .context("box_head.q_raw_proj")?;
        let coord_0 = linear(4, hidden_dim, vb.pp("coord_proj.0")).context("box_head.coord_proj.0")?;
        let coord_2 = linear(hidden_dim, hidden_dim, vb.pp("coord_proj.2")).context("box_head.coord_proj.2")?;

        let align_v = linear(hidden_dim, hidden_dim, vb.pp("align_v")).context("box_head.align_v")?;
        let align_q = linear(hidden_dim, hidden_dim, vb.pp("align_q")).context("box_head.align_q")?;
        let align_bias: f32 = vb
            .get((), "align_bias")
            .context("box_head.align_bias")?
            .to_dtype(DType::F32)?
            .to_scalar()?;

        let xattn1 = PyTorchMha::load(hidden_dim, num_heads, vb.pp("xattn1")).context("box_head.xattn1")?;
        let xnorm1 = LayerNorm::load(hidden_dim, 1e-5, vb.pp("xnorm1")).context("box_head.xnorm1")?;
        let xffn1 = FfnBlock::load(hidden_dim, vb.pp("xffn1")).context("box_head.xffn1")?;

        let v_sattn = PyTorchMha::load(hidden_dim, num_heads, vb.pp("v_sattn")).context("box_head.v_sattn")?;
        let v_snorm = LayerNorm::load(hidden_dim, 1e-5, vb.pp("v_snorm")).context("box_head.v_snorm")?;
        let v_sffn = FfnBlock::load(hidden_dim, vb.pp("v_sffn")).context("box_head.v_sffn")?;

        let xattn2 = PyTorchMha::load(hidden_dim, num_heads, vb.pp("xattn2")).context("box_head.xattn2")?;
        let xnorm2 = LayerNorm::load(hidden_dim, 1e-5, vb.pp("xnorm2")).context("box_head.xnorm2")?;
        let xffn2 = FfnBlock::load(hidden_dim, vb.pp("xffn2")).context("box_head.xffn2")?;

        let q_film = linear(hidden_dim, hidden_dim * 2, vb.pp("q_film")).context("box_head.q_film")?;
        let conv1 = SepConv2dBlock::load(hidden_dim, 1, vb.pp("conv1")).context("box_head.conv1")?;
        let conv2 = SepConv2dBlock::load(hidden_dim, 2, vb.pp("conv2")).context("box_head.conv2")?;

        let half_d = hidden_dim / 2;
        let mask_c0_w = vb.get((half_d, hidden_dim + 1, 3, 3), "mask_head.0.weight")?;
        let mask_c0_b = vb.get(half_d, "mask_head.0.bias")?.reshape((1, half_d, 1, 1))?;
        let mask_gn = GroupNorm::load(8, half_d, 1e-5, vb.pp("mask_head.1"))?;
        let mask_c3_w = vb.get((1, half_d, 1, 1), "mask_head.3.weight")?;
        let mask_c3_b = vb.get(1, "mask_head.3.bias")?.reshape((1, 1, 1, 1))?;

        let edge_in = hidden_dim * 3 + 2;
        let y_head = EdgeHead::load(edge_in, hidden_dim, vb.pp("y_head")).context("box_head.y_head")?;
        let x_head = EdgeHead::load(edge_in, hidden_dim, vb.pp("x_head")).context("box_head.x_head")?;

        let conf_in = hidden_dim * 2 + 10;
        let conf_ln = LayerNorm::load(conf_in, 1e-5, vb.pp("conf_head.0")).context("box_head.conf_head.0")?;
        let conf_fc1 = linear(conf_in, hidden_dim, vb.pp("conf_head.1")).context("box_head.conf_head.1")?;
        let conf_fc2 = linear(hidden_dim, 1, vb.pp("conf_head.3")).context("box_head.conf_head.3")?;

        Ok(Self {
            vis_proj,
            vis_raw_proj,
            mag_proj,
            ctx_proj,
            q_proj,
            q_raw_proj,
            coord_0,
            coord_2,
            align_v,
            align_q,
            align_bias: align_bias as f64,
            xattn1,
            xnorm1,
            xffn1,
            v_sattn,
            v_snorm,
            v_sffn,
            xattn2,
            xnorm2,
            xffn2,
            q_film,
            conv1,
            conv2,
            mask_c0_w,
            mask_c0_b,
            mask_gn,
            mask_c3_w,
            mask_c3_b,
            y_head,
            x_head,
            conf_ln,
            conf_fc1,
            conf_fc2,
            hidden_dim,
            device: device.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_single(
        &self,
        vis_patches: &Tensor,          // [hp*wp, vis_dim]
        hp: usize,
        wp: usize,
        ctx_vis: &Tensor,              // [hg*wg, text_dim]
        hg: usize,
        wg: usize,
        q_tokens: &Tensor,             // [Lq, text_dim]
        q_raw_tokens: Option<&Tensor>, // [Lq, text_dim]
        input_tokens: usize,
    ) -> Result<BoxPrediction> {
        let n_p = hp * wp;
        let vp = vis_patches.narrow(0, 0, n_p)?.to_dtype(DType::F32)?;
        let cv = ctx_vis.narrow(0, 0, hg * wg)?.to_dtype(DType::F32)?;
        let qt = q_tokens.to_dtype(DType::F32)?;

        // log1p(norm) z-scored with Bessel's correction (matching PyTorch .std(dim=0))
        let norms: Vec<f32> = vp.sqr()?.sum(D::Minus1)?.sqrt()?.to_vec1()?;
        let log_mags: Vec<f32> = norms.iter().map(|&v| v.ln_1p()).collect();
        let n_f = (log_mags.len().max(1)) as f64;
        let mean_m = log_mags.iter().map(|&v| v as f64).sum::<f64>() / n_f;
        let var_m = if log_mags.len() > 1 {
            log_mags
                .iter()
                .map(|&v| {
                    let d = (v as f64) - mean_m;
                    d * d
                })
                .sum::<f64>()
                / ((log_mags.len() - 1) as f64)
        } else {
            0.0
        };
        let std_m = var_m.sqrt().max(1e-4);
        let z_mags: Vec<f32> = log_mags
            .iter()
            .map(|&v| (((v as f64) - mean_m) / std_m) as f32)
            .collect();
        let log_mag_t = Tensor::from_vec(z_mags, (n_p, 1), &self.device)?;

        // Upsample contextualized UltraBERT visual tokens [hg, wg, D] -> [hp, wp, D]
        let cv_2d = self
            .ctx_proj
            .forward(&cv)?
            .reshape((hg, wg, self.hidden_dim))?
            .permute((2, 0, 1))?
            .contiguous()?; // [D, hg, wg]
        let cv_up = interpolate_bilinear_2d_chw(&cv_2d, hp, wp)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((n_p, self.hidden_dim))?;

        // Normalized 2D coordinate grid
        let ys: Vec<f32> = (0..hp).map(|i| (i as f32 + 0.5) / (hp as f32)).collect();
        let xs: Vec<f32> = (0..wp).map(|j| (j as f32 + 0.5) / (wp as f32)).collect();
        let mut coords = Vec::with_capacity(n_p * 4);
        for &y in &ys {
            for &x in &xs {
                coords.push(y);
                coords.push(x);
                coords.push(y - 0.5);
                coords.push(x - 0.5);
            }
        }
        let coords_t = Tensor::from_vec(coords, (n_p, 4), &self.device)?;
        let coord_emb = self
            .coord_2
            .forward(&self.coord_0.forward(&coords_t)?.gelu_erf()?)?;

        let f_vis = ((self.vis_proj.forward(&vp)? + self.vis_raw_proj.forward(&(&vp * 0.04)?)?)?
            + self.mag_proj.forward(&log_mag_t)?)?;
        let f_vis = (f_vis + cv_up)?;
        let f = (&f_vis + coord_emb)?;

        let mut qf = self.q_proj.forward(&qt)?;
        if let Some(qraw) = q_raw_tokens {
            if qraw.dim(0)? == qt.dim(0)? {
                qf = (qf + self.q_raw_proj.forward(&qraw.to_dtype(DType::F32)?)?)?;
            }
        }
        let qf = qf.unsqueeze(0)?; // [1, Lq, D]
        let q_pool = qf.mean(1)?; // [1, D]

        // Direct vision-text alignment similarity map
        let va = l2_normalize_last_dim(&self.align_v.forward(&f_vis)?, 1e-12)?; // [N, D]
        let qa = l2_normalize_last_dim(&self.align_q.forward(&q_pool)?, 1e-12)?; // [1, D]
        let align_logits = ((va.matmul(&qa.t()?)?.squeeze(D::Minus1)? * 10.0)? + self.align_bias)?
            .reshape((hp, wp))?;

        // Cross-attn 1 -> Visual self-attn -> Cross-attn 2
        let mut f_seq = f.unsqueeze(0)?;
        let a1 = self.xattn1.forward(&self.xnorm1.forward(&f_seq)?, &qf, &qf)?;
        f_seq = (f_seq + a1)?;
        f_seq = (&f_seq + self.xffn1.forward(&f_seq)?)?;

        let vs_in = self.v_snorm.forward(&f_seq)?;
        let sa = self.v_sattn.forward(&vs_in, &vs_in, &vs_in)?;
        f_seq = (f_seq + sa)?;
        f_seq = (&f_seq + self.v_sffn.forward(&f_seq)?)?;

        let a2 = self.xattn2.forward(&self.xnorm2.forward(&f_seq)?, &qf, &qf)?;
        f_seq = (f_seq + a2)?;
        f_seq = (&f_seq + self.xffn2.forward(&f_seq)?)?;

        // FiLM conditioning + 2D spatial conv refinement
        let film = self.q_film.forward(&q_pool)?; // [1, 2D]
        let gamma = film.narrow(1, 0, self.hidden_dim)?.unsqueeze(1)?; // [1, 1, D]
        let beta = film.narrow(1, self.hidden_dim, self.hidden_dim)?.unsqueeze(1)?;
        let scale_f = ((gamma.tanh()? * 0.2)? + 1.0)?;
        f_seq = f_seq
            .broadcast_mul(&scale_f)?
            .broadcast_add(&(beta * 0.2)?)?;

        let f_2d = f_seq
            .squeeze(0)?
            .reshape((hp, wp, self.hidden_dim))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)?; // [1, D, hp, wp]
        let f_2d = self.conv2.forward(&self.conv1.forward(&f_2d)?)?.squeeze(0)?; // [D, hp, wp]

        // Dense 2D foreground mask prediction
        let mask_in = Tensor::cat(&[&f_2d, &align_logits.unsqueeze(0)?], 0)?.unsqueeze(0)?;
        let m_h = mask_in
            .conv2d(&self.mask_c0_w, 1, 1, 1, 1)?
            .broadcast_add(&self.mask_c0_b)?;
        let m_h = self.mask_gn.forward(&m_h)?.gelu_erf()?;
        let mask_logits = m_h
            .conv2d(&self.mask_c3_w, 0, 1, 1, 1)?
            .broadcast_add(&self.mask_c3_b)?
            .squeeze(0)?
            .squeeze(0)?; // [hp, wp]
        let mask_prob = ops::sigmoid(&mask_logits)?; // [hp, wp]
        let f_masked = f_2d.broadcast_mul(&mask_prob.unsqueeze(0)?)?; // [D, hp, wp]

        // Mask-gated marginal 1D edge pooling
        let y_feat = Tensor::cat(
            &[
                f_2d.mean(2)?,
                f_2d.max(2)?,
                f_masked.mean(2)?,
                mask_prob.mean(1)?.unsqueeze(0)?,
                mask_prob.max(1)?.unsqueeze(0)?,
            ],
            0,
        )?
        .t()?
        .contiguous()?; // [hp, 3D+2]

        let x_feat = Tensor::cat(
            &[
                f_2d.mean(1)?,
                f_2d.max(1)?,
                f_masked.mean(1)?,
                mask_prob.mean(0)?.unsqueeze(0)?,
                mask_prob.max(0)?.unsqueeze(0)?,
            ],
            0,
        )?
        .t()?
        .contiguous()?; // [wp, 3D+2]

        let y_out: Vec<Vec<f32>> = self.y_head.forward(&y_feat)?.to_vec2()?; // [hp][4]
        let x_out: Vec<Vec<f32>> = self.x_head.forward(&x_feat)?.to_vec2()?; // [wp][4]

        let softmax_1d = |vals: &[f32]| -> Vec<f64> {
            let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = vals.iter().map(|&v| ((v as f64) - mx).exp()).collect();
            let s: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / s).collect()
        };

        let y_top_l: Vec<f32> = y_out.iter().map(|r| r[0]).collect();
        let y_bot_l: Vec<f32> = y_out.iter().map(|r| r[1]).collect();
        let x_left_l: Vec<f32> = x_out.iter().map(|r| r[0]).collect();
        let x_right_l: Vec<f32> = x_out.iter().map(|r| r[1]).collect();

        let p_top = softmax_1d(&y_top_l);
        let p_bot = softmax_1d(&y_bot_l);
        let p_left = softmax_1d(&x_left_l);
        let p_right = softmax_1d(&x_right_l);

        let dy = 0.5 / (hp as f64);
        let dx = 0.5 / (wp as f64);
        let top_raw: f64 = (0..hp)
            .map(|i| p_top[i] * ((ys[i] as f64) + dy * (y_out[i][2] as f64).tanh()))
            .sum();
        let bot_raw: f64 = (0..hp)
            .map(|i| p_bot[i] * ((ys[i] as f64) + dy * (y_out[i][3] as f64).tanh()))
            .sum();
        let left_raw: f64 = (0..wp)
            .map(|j| p_left[j] * ((xs[j] as f64) + dx * (x_out[j][2] as f64).tanh()))
            .sum();
        let right_raw: f64 = (0..wp)
            .map(|j| p_right[j] * ((xs[j] as f64) + dx * (x_out[j][3] as f64).tanh()))
            .sum();

        let top = top_raw.min(bot_raw).clamp(0.0, 0.995);
        let bottom = top_raw.max(bot_raw).clamp(0.005, 1.0);
        let left = left_raw.min(right_raw).clamp(0.0, 0.995);
        let right = left_raw.max(right_raw).clamp(0.005, 1.0);

        // Soft inside-box weights for confidence prediction
        let sigmoid64 = |z: f64| 1.0 / (1.0 + (-z).exp());
        let in_y: Vec<f64> = ys
            .iter()
            .map(|&y| {
                sigmoid64(((y as f64) - top) * (hp as f64 * 2.0))
                    * sigmoid64((bottom - (y as f64)) * (hp as f64 * 2.0))
            })
            .collect();
        let in_x: Vec<f64> = xs
            .iter()
            .map(|&x| {
                sigmoid64(((x as f64) - left) * (wp as f64 * 2.0))
                    * sigmoid64((right - (x as f64)) * (wp as f64 * 2.0))
            })
            .collect();

        let mut box_w_raw = Vec::with_capacity(hp * wp);
        let mut bw_sum = 0.0_f64;
        for &iy in &in_y {
            for &ix in &in_x {
                let v = iy * ix;
                box_w_raw.push(v);
                bw_sum += v;
            }
        }
        let inv_bw = 1.0 / bw_sum.max(1e-6);
        let box_w_f32: Vec<f32> = box_w_raw.iter().map(|&v| (v * inv_bw) as f32).collect();
        let box_w_t = Tensor::from_vec(box_w_f32.clone(), (1, hp, wp), &self.device)?;

        let region_feat = f_2d.broadcast_mul(&box_w_t)?.sum((1, 2))?; // [D]

        let sharp = |p: &[f64]| -> (f32, f32) {
            let denom = (p.len() as f64).ln().max(1e-6);
            let ent: f64 = -p.iter().map(|&v| v * v.max(1e-8).ln()).sum::<f64>() / denom;
            let mx = p.iter().copied().fold(0.0_f64, f64::max);
            (mx as f32, (1.0 - ent) as f32)
        };
        let (s_t, e_t) = sharp(&p_top);
        let (s_b, e_b) = sharp(&p_bot);
        let (s_l, e_l) = sharp(&p_left);
        let (s_r, e_r) = sharp(&p_right);

        let mask_vals: Vec<f32> = mask_prob.flatten_all()?.to_vec1()?;
        let m_max = mask_vals.iter().copied().fold(0.0_f32, f32::max);
        let m_in: f32 = mask_vals
            .iter()
            .zip(box_w_f32.iter())
            .map(|(&m, &w)| m * w)
            .sum();

        let stats = Tensor::from_vec(
            vec![s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, m_max, m_in],
            10,
            &self.device,
        )?;
        let conf_in = Tensor::cat(&[&region_feat, &q_pool.squeeze(0)?, &stats], 0)?.unsqueeze(0)?;
        let conf_logit: f32 = self
            .conf_fc2
            .forward(&self.conf_fc1.forward(&self.conf_ln.forward(&conf_in)?)?.gelu_erf()?)?
            .squeeze(0)?
            .squeeze(0)?
            .to_scalar()?;
        let conf = sigmoid64(conf_logit as f64);

        let round4 = |v: f64| (v * 10000.0).round() / 10000.0;
        Ok(BoxPrediction {
            top: round4(top),
            left: round4(left),
            bottom: round4(bottom),
            right: round4(right),
            confidence: round4(conf),
            input_tokens,
        })
    }
}
