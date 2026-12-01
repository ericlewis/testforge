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
    w_qkv: Tensor, // [D, 3*D] for self-attention
    b_qkv: Tensor, // [3*D]
    w_q: Tensor,   // [D, D] for cross-attention
    w_kv: Tensor,  // [D, 2*D] for cross-attention
    b_q: Tensor,   // [D]
    b_kv: Tensor,  // [2*D]
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl PyTorchMha {
    fn load(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let in_w = vb.get((3 * dim, dim), "in_proj_weight")?;
        let in_b = vb.get(3 * dim, "in_proj_bias")?;
        let w_qkv = in_w.t()?.contiguous()?;
        let b_qkv = in_b.clone();
        let w_q = in_w.narrow(0, 0, dim)?.t()?.contiguous()?;
        let w_kv = in_w.narrow(0, dim, 2 * dim)?.t()?.contiguous()?;
        let b_q = in_b.narrow(0, 0, dim)?;
        let b_kv = in_b.narrow(0, dim, 2 * dim)?;
        let out_proj = linear(dim, dim, vb.pp("out_proj"))?;
        let head_dim = dim / num_heads;
        Ok(Self {
            w_qkv,
            b_qkv,
            w_q,
            w_kv,
            b_q,
            b_kv,
            out_proj,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward_self(&self, x: &Tensor) -> Result<Tensor> {
        let (b, lq, d) = x.dims3()?;
        let qkv = x
            .reshape((b * lq, d))?
            .matmul(&self.w_qkv)?
            .broadcast_add(&self.b_qkv)?
            .reshape((b, lq, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
        let attn = sdpa_dense(&q, &k, &v, None, self.scale)?;
        let out = attn.transpose(1, 2)?.contiguous()?.reshape((b, lq, d))?;
        Ok(self.out_proj.forward(&out)?)
    }

    fn forward(&self, q_in: &Tensor, kv_in: &Tensor) -> Result<Tensor> {
        self.forward_masked(q_in, kv_in, None)
    }

    fn forward_masked(
        &self,
        q_in: &Tensor,
        kv_in: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, lq, d) = q_in.dims3()?;
        let lk = kv_in.dim(1)?;
        let q = q_in
            .reshape((b * lq, d))?
            .matmul(&self.w_q)?
            .broadcast_add(&self.b_q)?
            .reshape((b, lq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let kv = kv_in
            .reshape((b * lk, d))?
            .matmul(&self.w_kv)?
            .broadcast_add(&self.b_kv)?
            .reshape((b, lk, 2, self.num_heads, self.head_dim))?;
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let attn = sdpa_dense(&q, &k, &v, mask, self.scale)?;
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
    /// Pre-extracted 9 spatial taps (`[1, D, 1, 1]`) for 3×3 depthwise conv.
    /// Avoids Candle's non-cuDNN `conv2d(..., groups=D)` Rust loop that launches
    /// `D` (`256`) separate `narrow` + `im2col` + `SGEMM` CUDA kernels per block!
    dw_taps: [Tensor; 9],
    dw_b: Tensor,    // [1, D, 1, 1]
    gn: GroupNorm,   // GroupNorm(8, D)
    pw1_w: Tensor,   // [2D, D] for zero-permute CHW pointwise GEMM
    pw1_b: Tensor,   // [1, 2D, 1]
    pw2_w: Tensor,   // [D, 2D] for zero-permute CHW pointwise GEMM
    pw2_b: Tensor,   // [1, D, 1]
    dim: usize,
    dilation: usize,
}

impl SepConv2dBlock {
    fn load(dim: usize, dilation: usize, vb: VarBuilder) -> Result<Self> {
        let dw_w = vb.get((dim, 1, 3, 3), "dw.weight")?;
        let mut taps_vec = Vec::with_capacity(9);
        for kh in 0..3 {
            for kw in 0..3 {
                let tap = dw_w
                    .narrow(2, kh, 1)?
                    .narrow(3, kw, 1)?
                    .reshape((1, dim, 1, 1))?
                    .contiguous()?;
                taps_vec.push(tap);
            }
        }
        let dw_taps: [Tensor; 9] = taps_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 9 depthwise 3x3 taps"))?;
        let dw_b = vb.get(dim, "dw.bias")?.reshape((1, dim, 1, 1))?;
        let gn = GroupNorm::load(8, dim, 1e-5, vb.pp("gn"))?;
        let pw1_w = vb
            .get((dim * 2, dim, 1, 1), "pw1.weight")?
            .reshape((dim * 2, dim))?
            .contiguous()?;
        let pw1_b = vb.get(dim * 2, "pw1.bias")?.reshape((1, dim * 2, 1))?;
        let pw2_w = vb
            .get((dim, dim * 2, 1, 1), "pw2.weight")?
            .reshape((dim, dim * 2))?
            .contiguous()?;
        let pw2_b = vb.get(dim, "pw2.bias")?.reshape((1, dim, 1))?;
        Ok(Self {
            dw_taps,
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
        let (b, c, h_dim, w_dim) = x.dims4()?;
        debug_assert_eq!(c, self.dim);
        let d = self.dilation;
        let x_pad = x.pad_with_zeros(2, d, d)?.pad_with_zeros(3, d, d)?;
        let mut acc: Option<Tensor> = None;
        for kh in 0..3 {
            let row = x_pad.narrow(2, kh * d, h_dim)?;
            for kw in 0..3 {
                let patch = row.narrow(3, kw * d, w_dim)?;
                let term = patch.broadcast_mul(&self.dw_taps[kh * 3 + kw])?;
                acc = Some(match acc {
                    None => term,
                    Some(prev) => (prev + term)?,
                });
            }
        }
        let h = acc.unwrap().broadcast_add(&self.dw_b)?;
        let h = self.gn.forward(&h)?;
        // Zero-permute 1×1 pointwise conv via CHW matmul: [2D, D] @ [B, D, H*W] -> [B, 2D, H*W]
        let hw = h_dim * w_dim;
        let h_flat = h.reshape((b, c, hw))?;
        let h1 = if b == 1 {
            self.pw1_w
                .matmul(&h_flat.squeeze(0)?)?
                .unsqueeze(0)?
                .broadcast_add(&self.pw1_b)?
                .gelu_erf()?
        } else {
            self.pw1_w
                .broadcast_matmul(&h_flat)?
                .broadcast_add(&self.pw1_b)?
                .gelu_erf()?
        };
        let h2 = if b == 1 {
            self.pw2_w
                .matmul(&h1.squeeze(0)?)?
                .unsqueeze(0)?
                .broadcast_add(&self.pw2_b)?
        } else {
            self.pw2_w
                .broadcast_matmul(&h1)?
                .broadcast_add(&self.pw2_b)?
        };
        let h_out = h2.reshape((b, c, h_dim, w_dim))?;
        Ok((x + h_out)?)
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

/// Optional FP32 residual cross-image adapter (`box_head.cross_ref.*`) for `SpatialBoxHead v2.5`.
/// See `docs/SPATIAL_BOX_V25_SERVING_SPEC.md` for the PyTorch <-> Candle parity contract.
pub struct CrossRefAdapter {
    sim_c0_w: Tensor,      // [hidden_dim, 4, 3, 3]
    sim_c0_b: Tensor,      // [1, hidden_dim, 1, 1]
    sim_gn: GroupNorm,     // GroupNorm(8, hidden_dim, eps=1e-5)
    sim_c3_w_flat: Tensor, // [hidden_dim, hidden_dim]
    sim_c3_b_flat: Tensor, // [hidden_dim, 1]
    align_w: Tensor,       // [4, 1, 1]
    align_b: f64,
    conf_fc0: Linear, // Linear(4 -> hidden_dim)
    conf_fc2: Linear, // Linear(hidden_dim -> 1)
    hidden_dim: usize,
}

impl CrossRefAdapter {
    pub fn try_load(hidden_dim: usize, vb: VarBuilder) -> Result<Option<Self>> {
        if !vb.contains_tensor("sim_proj.0.weight") {
            return Ok(None);
        }
        let sim_c0_w = vb
            .get((hidden_dim, 4, 3, 3), "sim_proj.0.weight")
            .context("box_head.cross_ref.sim_proj.0.weight")?
            .to_dtype(DType::F32)?;
        let sim_c0_b = vb
            .get(hidden_dim, "sim_proj.0.bias")
            .context("box_head.cross_ref.sim_proj.0.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, hidden_dim, 1, 1))?;
        let sim_gn = GroupNorm::load(8, hidden_dim, 1e-5, vb.pp("sim_proj.1"))
            .context("box_head.cross_ref.sim_proj.1")?;
        let sim_c3_w_flat = vb
            .get((hidden_dim, hidden_dim, 1, 1), "sim_proj.3.weight")
            .context("box_head.cross_ref.sim_proj.3.weight")?
            .to_dtype(DType::F32)?
            .reshape((hidden_dim, hidden_dim))?;
        let sim_c3_b_flat = vb
            .get(hidden_dim, "sim_proj.3.bias")
            .context("box_head.cross_ref.sim_proj.3.bias")?
            .to_dtype(DType::F32)?
            .reshape((hidden_dim, 1))?;
        let align_w = vb
            .get(4, "align_w")
            .context("box_head.cross_ref.align_w")?
            .to_dtype(DType::F32)?
            .reshape((4, 1, 1))?;
        let align_b: f32 = vb
            .get((), "align_b")
            .context("box_head.cross_ref.align_b")?
            .to_dtype(DType::F32)?
            .to_scalar()?;
        let conf_fc0 = linear(4, hidden_dim, vb.pp("conf_delta.0"))
            .context("box_head.cross_ref.conf_delta.0")?;
        let conf_fc2 = linear(hidden_dim, 1, vb.pp("conf_delta.2"))
            .context("box_head.cross_ref.conf_delta.2")?;
        Ok(Some(Self {
            sim_c0_w,
            sim_c0_b,
            sim_gn,
            sim_c3_w_flat,
            sim_c3_b_flat,
            align_w,
            align_b: align_b as f64,
            conf_fc0,
            conf_fc2,
            hidden_dim,
        }))
    }

    /// Projects `[4, hp, wp]` similarity map into `[hp * wp, hidden_dim]` residual features.
    pub fn project_sim_map(&self, sim_map_2d: &Tensor) -> Result<Tensor> {
        let (_, hp, wp) = sim_map_2d.dims3()?;
        let x = sim_map_2d.unsqueeze(0)?; // [1, 4, hp, wp]
        let h = x
            .conv2d(&self.sim_c0_w, 1, 1, 1, 1)?
            .broadcast_add(&self.sim_c0_b)?;
        let h = self.sim_gn.forward(&h)?.gelu_erf()?;
        let out = self
            .sim_c3_w_flat
            .matmul(&h.reshape((self.hidden_dim, hp * wp))?)?
            .broadcast_add(&self.sim_c3_b_flat)?; // [D, hp*wp]
        Ok(out.t()?.contiguous()?)
    }

    /// Computes `[hp, wp]` additive cross-image shift for `align_logits`.
    pub fn align_shift(&self, sim_map_2d: &Tensor) -> Result<Tensor> {
        let weighted = sim_map_2d.broadcast_mul(&self.align_w)?.sum(0)?;
        Ok((weighted + self.align_b)?)
    }

    /// Computes scalar additive confidence logit adjustment from `[4]` global similarity stats.
    pub fn conf_delta_scalar(&self, sim_stats: &Tensor) -> Result<f64> {
        let h = self.conf_fc0.forward(&sim_stats.unsqueeze(0)?)?.gelu_erf()?;
        let v: f32 = self
            .conf_fc2
            .forward(&h)?
            .squeeze(0)?
            .squeeze(0)?
            .to_scalar()?;
        Ok(v as f64)
    }
}

/// Computes dense 4-channel FP32 SigLIP2 cross-image cosine similarity maps (`[4, hp, wp]`)
/// and global scalar summary (`[4]`) matching `docs/SPATIAL_BOX_V25_SERVING_SPEC.md` Step C.
pub fn compute_cross_ref_maps(
    vis_scene: &Tensor,   // [>= hp*wp, vis_dim]
    vis_ref_all: &Tensor, // [n_ref, vis_dim]
    hp: usize,
    wp: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let n_p = hp * wp;
    let vs = l2_normalize_last_dim(&vis_scene.narrow(0, 0, n_p)?.to_dtype(DType::F32)?, 1e-6)?;
    let vr = l2_normalize_last_dim(&vis_ref_all.to_dtype(DType::F32)?, 1e-6)?;
    let n_ref = vr.dim(0)?;
    anyhow::ensure!(
        n_p > 0 && n_ref > 0,
        "compute_cross_ref_maps requires non-empty scene ({n_p}) and exemplar ({n_ref}) patches"
    );

    let s_mat = vs.matmul(&vr.t()?.contiguous()?)?; // [n_p, n_ref]
    let s_rows: Vec<Vec<f32>> = s_mat.to_vec2()?;

    let k = n_ref.min(3);
    let mut sim_max = Vec::with_capacity(n_p);
    let mut sim_top3 = Vec::with_capacity(n_p);
    let mut sim_mean = Vec::with_capacity(n_p);

    for row in &s_rows {
        let mut top = [f32::NEG_INFINITY; 3];
        let mut sum = 0.0_f64;
        for &val in row {
            sum += val as f64;
            if val > top[0] {
                top[2] = top[1];
                top[1] = top[0];
                top[0] = val;
            } else if val > top[1] {
                top[2] = top[1];
                top[1] = val;
            } else if val > top[2] {
                top[2] = val;
            }
        }
        sim_max.push(top[0]);
        let topk_mean = (top[..k].iter().map(|&v| v as f64).sum::<f64>() / (k as f64)) as f32;
        sim_top3.push(topk_mean);
        sim_mean.push((sum / (n_ref as f64)) as f32);
    }

    let mean_max = sim_max.iter().map(|&v| v as f64).sum::<f64>() / (n_p as f64);
    let var_max = sim_max
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean_max;
            d * d
        })
        .sum::<f64>()
        / (n_p as f64); // unbiased=False
    let std_max = var_max.sqrt().max(1e-4);
    let sim_z: Vec<f32> = sim_max
        .iter()
        .map(|&v| (((v as f64) - mean_max) / std_max) as f32)
        .collect();

    let max_sim_max = sim_max.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_sim_top3 = sim_top3.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_sim_z = sim_z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sorted_max = sim_max.clone();
    sorted_max.sort_by(f32::total_cmp);
    // PyTorch `torch.median` returns lower median `sorted[(n - 1) // 2]`.
    let lower_median_max = sorted_max[(n_p - 1) / 2];

    let mut map_data = Vec::with_capacity(4 * n_p);
    map_data.extend_from_slice(&sim_max);
    map_data.extend_from_slice(&sim_top3);
    map_data.extend_from_slice(&sim_mean);
    map_data.extend_from_slice(&sim_z);

    let sim_map_2d = Tensor::from_vec(map_data, (4, hp, wp), device)?;
    let sim_stats = Tensor::from_vec(
        vec![
            max_sim_max,
            max_sim_top3,
            max_sim_z,
            max_sim_max - lower_median_max,
        ],
        4,
        device,
    )?;
    Ok((sim_map_2d, sim_stats))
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
    mask_c3_w_flat: Tensor,
    mask_c3_b_flat: Tensor,

    y_head: EdgeHead,
    x_head: EdgeHead,

    conf_ln: LayerNorm,
    conf_fc1: Linear,
    conf_fc2: Linear,

    cross_ref: Option<CrossRefAdapter>,
    cross_ref_zeroshot_alpha: f64,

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
        let mask_c3_w_flat = vb
            .get((1, half_d, 1, 1), "mask_head.3.weight")?
            .reshape((1, half_d))?;
        let mask_c3_b_flat = vb.get(1, "mask_head.3.bias")?.reshape((1, 1))?;

        let edge_in = hidden_dim * 3 + 2;
        let y_head = EdgeHead::load(edge_in, hidden_dim, vb.pp("y_head")).context("box_head.y_head")?;
        let x_head = EdgeHead::load(edge_in, hidden_dim, vb.pp("x_head")).context("box_head.x_head")?;

        let conf_in = hidden_dim * 2 + 10;
        let conf_ln = LayerNorm::load(conf_in, 1e-5, vb.pp("conf_head.0")).context("box_head.conf_head.0")?;
        let conf_fc1 = linear(conf_in, hidden_dim, vb.pp("conf_head.1")).context("box_head.conf_head.1")?;
        let conf_fc2 = linear(hidden_dim, 1, vb.pp("conf_head.3")).context("box_head.conf_head.3")?;

        let cross_ref = CrossRefAdapter::try_load(hidden_dim, vb.pp("cross_ref"))
            .context("box_head.cross_ref")?;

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
            mask_c3_w_flat,
            mask_c3_b_flat,
            y_head,
            x_head,
            conf_ln,
            conf_fc1,
            conf_fc2,
            cross_ref,
            cross_ref_zeroshot_alpha: 0.0,
            hidden_dim,
            device: device.clone(),
        })
    }

    pub fn has_cross_ref(&self) -> bool {
        self.cross_ref.is_some()
    }

    pub fn set_cross_ref_zeroshot_alpha(&mut self, alpha: f64) {
        self.cross_ref_zeroshot_alpha = alpha;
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
        self.forward_single_with_cross_ref(
            vis_patches,
            hp,
            wp,
            ctx_vis,
            hg,
            wg,
            q_tokens,
            q_raw_tokens,
            None,
            0,
            input_tokens,
        )
    }

    /// `SpatialBoxHead v2.5` forward pass supporting optional multi-image exemplar cross-reference.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_with_cross_ref(
        &self,
        vis_patches: &Tensor,          // [hp*wp, vis_dim]
        hp: usize,
        wp: usize,
        ctx_vis: &Tensor,              // [hg*wg, text_dim]
        hg: usize,
        wg: usize,
        q_tokens: &Tensor,             // [q_ref_len + Lq, text_dim]
        q_raw_tokens: Option<&Tensor>, // [Lq, text_dim]
        vis_ref_all: Option<&Tensor>,  // [n_ref, vis_dim]
        q_ref_len: usize,
        input_tokens: usize,
    ) -> Result<BoxPrediction> {
        let static_feats = self.prepare_image_static_feats(vis_patches, hp, wp)?;
        self.forward_single_with_static_feats(
            &static_feats,
            ctx_vis,
            hg,
            wg,
            q_tokens,
            q_raw_tokens,
            vis_ref_all,
            q_ref_len,
            input_tokens,
        )
    }
}

/// Precomputed image-only `SpatialBoxHead` tensors shared across multiple `box` questions
/// targeting the same image (avoids repeating `vis_proj`, `vis_raw_proj`, `mag_proj`, `coord_0/2`,
/// and `log_mag_t` normalization per question).
#[derive(Debug)]
pub struct BoxImageStaticFeats {
    pub vp: Tensor,        // [hp*wp, vis_dim] FP32
    pub base_vis: Tensor,  // [hp*wp, hidden_dim] FP32
    pub coord_emb: Tensor, // [hp*wp, hidden_dim] FP32
    pub ys: Vec<f32>,
    pub xs: Vec<f32>,
    pub hp: usize,
    pub wp: usize,
}

impl SpatialBoxHead {
    /// Precompute image-only static features on-device (zero D2H sync for Bessel `log1p(norm)`).
    pub fn prepare_image_static_feats(
        &self,
        vis_patches: &Tensor,
        hp: usize,
        wp: usize,
    ) -> Result<BoxImageStaticFeats> {
        let n_p = hp * wp;
        let vp = vis_patches.narrow(0, 0, n_p)?.to_dtype(DType::F32)?;

        // log1p(norm) z-scored with Bessel's correction (matching PyTorch .std(dim=0)) on-device
        let log_mags = (vp.sqr()?.sum(D::Minus1)?.sqrt()? + 1.0)?.log()?; // [n_p]
        let log_mag_t = if n_p > 1 {
            let mean = log_mags.mean_all()?;
            let centered = log_mags.broadcast_sub(&mean)?;
            let var = (centered.sqr()?.sum_all()? / ((n_p - 1) as f64))?;
            let eps = Tensor::new(1e-4_f32, &self.device)?;
            let std = var.sqrt()?.maximum(&eps)?;
            centered.broadcast_div(&std)?.unsqueeze(1)?
        } else {
            Tensor::zeros((n_p, 1), DType::F32, &self.device)?
        };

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

        let base_vis = ((self.vis_proj.forward(&vp)?
            + self.vis_raw_proj.forward(&(&vp * 0.04)?)?)?
            + self.mag_proj.forward(&log_mag_t)?)?;

        Ok(BoxImageStaticFeats {
            vp,
            base_vis,
            coord_emb,
            ys,
            xs,
            hp,
            wp,
        })
    }

    /// `SpatialBoxHead v2.5` forward pass reusing precomputed `BoxImageStaticFeats`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_with_static_feats(
        &self,
        static_feats: &BoxImageStaticFeats,
        ctx_vis: &Tensor,              // [hg*wg, text_dim]
        hg: usize,
        wg: usize,
        q_tokens: &Tensor,             // [q_ref_len + Lq, text_dim]
        q_raw_tokens: Option<&Tensor>, // [Lq, text_dim]
        vis_ref_all: Option<&Tensor>,  // [n_ref, vis_dim]
        q_ref_len: usize,
        input_tokens: usize,
    ) -> Result<BoxPrediction> {
        let hp = static_feats.hp;
        let wp = static_feats.wp;
        let n_p = hp * wp;
        let vp = &static_feats.vp;
        let ys = &static_feats.ys;
        let xs = &static_feats.xs;
        let cv = ctx_vis.narrow(0, 0, hg * wg)?.to_dtype(DType::F32)?;
        let qt = q_tokens.to_dtype(DType::F32)?;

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

        let cross_ref_data = match vis_ref_all {
            Some(vref) if vref.dim(0)? > 0 => {
                Some(compute_cross_ref_maps(vp, vref, hp, wp, &self.device)?)
            }
            _ => None,
        };

        let mut f_vis = (&static_feats.base_vis + cv_up)?;
        if let (Some((sim_map_2d, _)), Some(cr)) = (&cross_ref_data, &self.cross_ref) {
            f_vis = (f_vis + cr.project_sim_map(sim_map_2d)?)?;
        }
        let f = (&f_vis + &static_feats.coord_emb)?;

        let mut qf = self.q_proj.forward(&qt)?;
        if let Some(qraw) = q_raw_tokens {
            let l_total = qt.dim(0)?;
            let l_q = qraw.dim(0)?;
            if q_ref_len == 0 && l_q == l_total {
                qf = (qf + self.q_raw_proj.forward(&qraw.to_dtype(DType::F32)?)?)?;
            } else if q_ref_len > 0 && q_ref_len + l_q == l_total && l_q > 0 {
                // Bit-exact `q_raw_proj` slicing rule: apply `LnLinear` strictly to `q_text_toks`
                // so `q_raw_proj` bias never leaks onto the `ctx_ref` exemplar prefix.
                let qf_ref = qf.narrow(0, 0, q_ref_len)?;
                let qf_txt = (qf.narrow(0, q_ref_len, l_q)?
                    + self.q_raw_proj.forward(&qraw.to_dtype(DType::F32)?)?)?;
                qf = Tensor::cat(&[&qf_ref, &qf_txt], 0)?;
            }
        }
        let qf = qf.unsqueeze(0)?; // [1, Lq, D]
        let q_pool = qf.mean(1)?; // [1, D]

        // Direct vision-text alignment similarity map (+ optional cross-image similarity shift)
        let va = l2_normalize_last_dim(&self.align_v.forward(&f_vis)?, 1e-12)?; // [N, D]
        let qa = l2_normalize_last_dim(&self.align_q.forward(&q_pool)?, 1e-12)?; // [1, D]
        let mut align_logits = ((va.matmul(&qa.t()?)?.squeeze(D::Minus1)? * 10.0)? + self.align_bias)?
            .reshape((hp, wp))?;
        if let Some((sim_map_2d, _)) = &cross_ref_data {
            if let Some(cr) = &self.cross_ref {
                align_logits = (align_logits + cr.align_shift(sim_map_2d)?)?;
            } else if self.cross_ref_zeroshot_alpha != 0.0 {
                let sim_z = sim_map_2d.narrow(0, 3, 1)?.squeeze(0)?;
                align_logits = (align_logits + (sim_z * self.cross_ref_zeroshot_alpha)?)?;
            }
        }

        // Cross-attn 1 -> Visual self-attn -> Cross-attn 2
        let mut f_seq = f.unsqueeze(0)?;
        let a1 = self.xattn1.forward(&self.xnorm1.forward(&f_seq)?, &qf)?;
        f_seq = (f_seq + a1)?;
        f_seq = (&f_seq + self.xffn1.forward(&f_seq)?)?;

        let vs_in = self.v_snorm.forward(&f_seq)?;
        let sa = self.v_sattn.forward_self(&vs_in)?;
        f_seq = (f_seq + sa)?;
        f_seq = (&f_seq + self.v_sffn.forward(&f_seq)?)?;

        let a2 = self.xattn2.forward(&self.xnorm2.forward(&f_seq)?, &qf)?;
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
        let half_d = self.hidden_dim / 2;
        let mask_logits = self
            .mask_c3_w_flat
            .matmul(&m_h.reshape((half_d, n_p))?)?
            .broadcast_add(&self.mask_c3_b_flat)?
            .reshape((hp, wp))?; // [hp, wp]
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

        let y_out_t = self.y_head.forward(&y_feat)?.reshape(hp * 4)?;
        let x_out_t = self.x_head.forward(&x_feat)?.reshape(wp * 4)?;
        let mask_t = mask_prob.reshape(n_p)?;
        let packed: Vec<f32> = Tensor::cat(&[&y_out_t, &x_out_t, &mask_t], 0)?.to_vec1()?;
        let y_flat = &packed[..hp * 4];
        let x_flat = &packed[hp * 4..hp * 4 + wp * 4];
        let mask_vals = &packed[hp * 4 + wp * 4..];

        let softmax_1d = |vals: &[f32]| -> Vec<f64> {
            let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = vals.iter().map(|&v| ((v as f64) - mx).exp()).collect();
            let s: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / s).collect()
        };

        let y_top_l: Vec<f32> = (0..hp).map(|i| y_flat[i * 4]).collect();
        let y_bot_l: Vec<f32> = (0..hp).map(|i| y_flat[i * 4 + 1]).collect();
        let x_left_l: Vec<f32> = (0..wp).map(|j| x_flat[j * 4]).collect();
        let x_right_l: Vec<f32> = (0..wp).map(|j| x_flat[j * 4 + 1]).collect();

        let p_top = softmax_1d(&y_top_l);
        let p_bot = softmax_1d(&y_bot_l);
        let p_left = softmax_1d(&x_left_l);
        let p_right = softmax_1d(&x_right_l);

        let dy = 0.5 / (hp as f64);
        let dx = 0.5 / (wp as f64);
        let top_raw: f64 = (0..hp)
            .map(|i| p_top[i] * ((ys[i] as f64) + dy * (y_flat[i * 4 + 2] as f64).tanh()))
            .sum();
        let bot_raw: f64 = (0..hp)
            .map(|i| p_bot[i] * ((ys[i] as f64) + dy * (y_flat[i * 4 + 3] as f64).tanh()))
            .sum();
        let left_raw: f64 = (0..wp)
            .map(|j| p_left[j] * ((xs[j] as f64) + dx * (x_flat[j * 4 + 2] as f64).tanh()))
            .sum();
        let right_raw: f64 = (0..wp)
            .map(|j| p_right[j] * ((xs[j] as f64) + dx * (x_flat[j * 4 + 3] as f64).tanh()))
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
        let mut conf_logit: f64 = self
            .conf_fc2
            .forward(&self.conf_fc1.forward(&self.conf_ln.forward(&conf_in)?)?.gelu_erf()?)?
            .squeeze(0)?
            .squeeze(0)?
            .to_scalar::<f32>()? as f64;
        if let (Some((_, sim_stats)), Some(cr)) = (&cross_ref_data, &self.cross_ref) {
            conf_logit += cr.conf_delta_scalar(sim_stats)?;
        }
        let conf = sigmoid64(conf_logit);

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

    /// Batched `SpatialBoxHead` forward pass for `B` box questions targeting the same image
    /// (`BoxImageStaticFeats`), executing `ctx_proj`, bilinear upsample, `xattn1`, `v_sattn`,
    /// `xattn2`, `conv1`/`conv2`, mask head, edge heads, and confidence head in batched GPU calls.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_static_feats(
        &self,
        static_feats: &BoxImageStaticFeats,
        ctx_vis_list: &[Tensor],
        hg: usize,
        wg: usize,
        q_tokens_list: &[Tensor],
        q_raw_tokens_list: &[Option<Tensor>],
        input_tokens_list: &[usize],
    ) -> Result<Vec<BoxPrediction>> {
        let b = ctx_vis_list.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if b == 1 {
            let p = self.forward_single_with_static_feats(
                static_feats,
                &ctx_vis_list[0],
                hg,
                wg,
                &q_tokens_list[0],
                q_raw_tokens_list[0].as_ref(),
                None,
                0,
                input_tokens_list[0],
            )?;
            return Ok(vec![p]);
        }

        let hp = static_feats.hp;
        let wp = static_feats.wp;
        let n_p = hp * wp;
        let d = self.hidden_dim;
        let ys = &static_feats.ys;
        let xs = &static_feats.xs;

        // 1. Batched contextualized visual upsample: [B, hg*wg, text_dim] -> [B, n_p, D]
        let mut cv_rows = Vec::with_capacity(b);
        for cv in ctx_vis_list {
            cv_rows.push(cv.narrow(0, 0, hg * wg)?.to_dtype(DType::F32)?);
        }
        let cv_batch = Tensor::stack(&cv_rows, 0)?; // [B, hg*wg, text_dim]
        let cv_2d = self
            .ctx_proj
            .forward(&cv_batch)?
            .reshape((b, hg, wg, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .reshape((b * d, hg, wg))?;
        let cv_up = interpolate_bilinear_2d_chw(&cv_2d, hp, wp)?
            .reshape((b, d, hp, wp))?
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((b, n_p, d))?;

        let f_vis = static_feats.base_vis.unsqueeze(0)?.broadcast_add(&cv_up)?; // [B, n_p, D]
        let f = f_vis.broadcast_add(&static_feats.coord_emb.unsqueeze(0)?)?; // [B, n_p, D]

        // 2. Project queries, compute per-item q_pool, and right-pad qf to max_lq with k_mask
        let mut qf_items = Vec::with_capacity(b);
        let mut q_pool_rows = Vec::with_capacity(b);
        let mut q_lens = Vec::with_capacity(b);
        let mut max_lq = 0usize;
        for i in 0..b {
            let qt = q_tokens_list[i].to_dtype(DType::F32)?;
            let mut qf = self.q_proj.forward(&qt)?;
            if let Some(ref qraw) = q_raw_tokens_list[i] {
                if qraw.dim(0)? == qt.dim(0)? {
                    qf = (qf + self.q_raw_proj.forward(&qraw.to_dtype(DType::F32)?)?)?;
                }
            }
            let lq = qf.dim(0)?;
            max_lq = max_lq.max(lq);
            q_lens.push(lq);
            q_pool_rows.push(qf.mean(0)?);
            qf_items.push(qf);
        }
        let q_pool = Tensor::stack(&q_pool_rows, 0)?; // [B, D]

        let all_same_lq = q_lens.iter().all(|&l| l == max_lq);
        let (qf_batch, k_mask) = if all_same_lq {
            (Tensor::stack(&qf_items, 0)?, None)
        } else {
            let mut padded = Vec::with_capacity(b);
            let mut mask_vals = vec![0.0_f32; b * max_lq];
            for (i, qf) in qf_items.into_iter().enumerate() {
                let lq = q_lens[i];
                if lq < max_lq {
                    let pad = Tensor::zeros((max_lq - lq, d), DType::F32, &self.device)?;
                    padded.push(Tensor::cat(&[&qf, &pad], 0)?);
                    for j in lq..max_lq {
                        mask_vals[i * max_lq + j] = -1e9_f32;
                    }
                } else {
                    padded.push(qf);
                }
            }
            let mask_t = Tensor::from_vec(mask_vals, (b, 1, 1, max_lq), &self.device)?;
            (Tensor::stack(&padded, 0)?, Some(mask_t))
        };

        // 3. Batched direct vision-text alignment similarity map [B, hp, wp]
        let va = l2_normalize_last_dim(&self.align_v.forward(&f_vis)?, 1e-12)?; // [B, n_p, D]
        let qa = l2_normalize_last_dim(&self.align_q.forward(&q_pool)?, 1e-12)?; // [B, D]
        let align_logits =
            ((va.matmul(&qa.unsqueeze(2)?)?.squeeze(2)? * 10.0)? + self.align_bias)?
                .reshape((b, hp, wp))?;

        // 4. Batched Cross-attn 1 -> Visual self-attn -> Cross-attn 2
        let mut f_seq = f; // [B, n_p, D]
        let a1 = self.xattn1.forward_masked(
            &self.xnorm1.forward(&f_seq)?,
            &qf_batch,
            k_mask.as_ref(),
        )?;
        f_seq = (f_seq + a1)?;
        f_seq = (&f_seq + self.xffn1.forward(&f_seq)?)?;

        let vs_in = self.v_snorm.forward(&f_seq)?;
        let sa = self.v_sattn.forward_self(&vs_in)?;
        f_seq = (f_seq + sa)?;
        f_seq = (&f_seq + self.v_sffn.forward(&f_seq)?)?;

        let a2 = self.xattn2.forward_masked(
            &self.xnorm2.forward(&f_seq)?,
            &qf_batch,
            k_mask.as_ref(),
        )?;
        f_seq = (f_seq + a2)?;
        f_seq = (&f_seq + self.xffn2.forward(&f_seq)?)?;

        // 5. Batched FiLM conditioning + 2D spatial conv refinement [B, D, hp, wp]
        let film = self.q_film.forward(&q_pool)?; // [B, 2D]
        let gamma = film.narrow(1, 0, d)?.unsqueeze(1)?; // [B, 1, D]
        let beta = film.narrow(1, d, d)?.unsqueeze(1)?; // [B, 1, D]
        let scale_f = ((gamma.tanh()? * 0.2)? + 1.0)?;
        f_seq = f_seq
            .broadcast_mul(&scale_f)?
            .broadcast_add(&(beta * 0.2)?)?;

        let f_2d = f_seq
            .reshape((b, hp, wp, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?; // [B, D, hp, wp]
        let f_2d = self.conv2.forward(&self.conv1.forward(&f_2d)?)?; // [B, D, hp, wp]

        // 6. Batched dense 2D foreground mask prediction [B, hp, wp]
        let mask_in = Tensor::cat(&[&f_2d, &align_logits.unsqueeze(1)?], 1)?; // [B, D+1, hp, wp]
        let m_h = mask_in
            .conv2d(&self.mask_c0_w, 1, 1, 1, 1)?
            .broadcast_add(&self.mask_c0_b)?;
        let m_h = self.mask_gn.forward(&m_h)?.gelu_erf()?;
        let half_d = d / 2;
        let mask_logits = self
            .mask_c3_w_flat
            .broadcast_matmul(&m_h.reshape((b, half_d, n_p))?)?
            .broadcast_add(&self.mask_c3_b_flat.unsqueeze(0)?)?
            .reshape((b, hp, wp))?; // [B, hp, wp]
        let mask_prob = ops::sigmoid(&mask_logits)?; // [B, hp, wp]
        let f_masked = f_2d.broadcast_mul(&mask_prob.unsqueeze(1)?)?; // [B, D, hp, wp]

        // 7. Batched mask-gated marginal 1D edge pooling
        let y_feat = Tensor::cat(
            &[
                f_2d.mean(3)?,
                f_2d.max(3)?,
                f_masked.mean(3)?,
                mask_prob.mean(2)?.unsqueeze(1)?,
                mask_prob.max(2)?.unsqueeze(1)?,
            ],
            1,
        )?
        .transpose(1, 2)?
        .contiguous()?; // [B, hp, 3D+2]

        let x_feat = Tensor::cat(
            &[
                f_2d.mean(2)?,
                f_2d.max(2)?,
                f_masked.mean(2)?,
                mask_prob.mean(1)?.unsqueeze(1)?,
                mask_prob.max(1)?.unsqueeze(1)?,
            ],
            1,
        )?
        .transpose(1, 2)?
        .contiguous()?; // [B, wp, 3D+2]

        let y_out_t = self.y_head.forward(&y_feat)?.reshape((b, hp * 4))?;
        let x_out_t = self.x_head.forward(&x_feat)?.reshape((b, wp * 4))?;
        let mask_t = mask_prob.reshape((b, n_p))?;
        let packed_all: Vec<Vec<f32>> =
            Tensor::cat(&[&y_out_t, &x_out_t, &mask_t], 1)?.to_vec2()?;

        let softmax_1d = |vals: &[f32]| -> Vec<f64> {
            let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = vals.iter().map(|&v| ((v as f64) - mx).exp()).collect();
            let s: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / s).collect()
        };
        let sigmoid64 = |z: f64| 1.0 / (1.0 + (-z).exp());
        let sharp = |p: &[f64]| -> (f32, f32) {
            let denom = (p.len() as f64).ln().max(1e-6);
            let ent: f64 = -p.iter().map(|&v| v * v.max(1e-8).ln()).sum::<f64>() / denom;
            let mx = p.iter().copied().fold(0.0_f64, f64::max);
            (mx as f32, (1.0 - ent) as f32)
        };

        let dy = 0.5 / (hp as f64);
        let dx = 0.5 / (wp as f64);
        let mut boxes = Vec::with_capacity(b);
        let mut box_w_flat = Vec::with_capacity(b * n_p);
        let mut stats_flat = Vec::with_capacity(b * 10);

        for row in &packed_all {
            let y_flat = &row[..hp * 4];
            let x_flat = &row[hp * 4..hp * 4 + wp * 4];
            let mask_flat = &row[hp * 4 + wp * 4..];
            let y_top_l: Vec<f32> = (0..hp).map(|i| y_flat[i * 4]).collect();
            let y_bot_l: Vec<f32> = (0..hp).map(|i| y_flat[i * 4 + 1]).collect();
            let x_left_l: Vec<f32> = (0..wp).map(|j| x_flat[j * 4]).collect();
            let x_right_l: Vec<f32> = (0..wp).map(|j| x_flat[j * 4 + 1]).collect();

            let p_top = softmax_1d(&y_top_l);
            let p_bot = softmax_1d(&y_bot_l);
            let p_left = softmax_1d(&x_left_l);
            let p_right = softmax_1d(&x_right_l);

            let top_raw: f64 = (0..hp)
                .map(|i| p_top[i] * ((ys[i] as f64) + dy * (y_flat[i * 4 + 2] as f64).tanh()))
                .sum();
            let bot_raw: f64 = (0..hp)
                .map(|i| p_bot[i] * ((ys[i] as f64) + dy * (y_flat[i * 4 + 3] as f64).tanh()))
                .sum();
            let left_raw: f64 = (0..wp)
                .map(|j| p_left[j] * ((xs[j] as f64) + dx * (x_flat[j * 4 + 2] as f64).tanh()))
                .sum();
            let right_raw: f64 = (0..wp)
                .map(|j| p_right[j] * ((xs[j] as f64) + dx * (x_flat[j * 4 + 3] as f64).tanh()))
                .sum();

            let top = top_raw.min(bot_raw).clamp(0.0, 0.995);
            let bottom = top_raw.max(bot_raw).clamp(0.005, 1.0);
            let left = left_raw.min(right_raw).clamp(0.0, 0.995);
            let right = left_raw.max(right_raw).clamp(0.005, 1.0);
            boxes.push((top, left, bottom, right));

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

            let mut bw_sum = 0.0_f64;
            let start_off = box_w_flat.len();
            for &iy in &in_y {
                for &ix in &in_x {
                    let v = iy * ix;
                    box_w_flat.push(v as f32);
                    bw_sum += v;
                }
            }
            let inv_bw = (1.0 / bw_sum.max(1e-6)) as f32;
            for w in &mut box_w_flat[start_off..] {
                *w *= inv_bw;
            }

            let mut m_max = 0.0_f32;
            let mut m_in = 0.0_f32;
            for (idx, &mv) in mask_flat.iter().enumerate() {
                if mv > m_max {
                    m_max = mv;
                }
                m_in += mv * box_w_flat[start_off + idx];
            }
            let (s_t, e_t) = sharp(&p_top);
            let (s_b, e_b) = sharp(&p_bot);
            let (s_l, e_l) = sharp(&p_left);
            let (s_r, e_r) = sharp(&p_right);
            stats_flat.extend_from_slice(&[s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, m_max, m_in]);
        }

        // 8. Batched confidence MLP [B, 2D+10] -> [B]
        let box_w_t = Tensor::from_vec(box_w_flat, (b, 1, hp, wp), &self.device)?;
        let region_feat = f_2d.broadcast_mul(&box_w_t)?.sum((2, 3))?; // [B, D]
        let stats_t = Tensor::from_vec(stats_flat, (b, 10), &self.device)?;
        let conf_in = Tensor::cat(&[&region_feat, &q_pool, &stats_t], 1)?; // [B, 2D+10]
        let conf_logits: Vec<f32> = self
            .conf_fc2
            .forward(&self.conf_fc1.forward(&self.conf_ln.forward(&conf_in)?)?.gelu_erf()?)?
            .squeeze(1)?
            .to_vec1()?;

        let round4 = |v: f64| (v * 10000.0).round() / 10000.0;
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let (top, left, bottom, right) = boxes[bi];
            let conf = sigmoid64(conf_logits[bi] as f64);
            out.push(BoxPrediction {
                top: round4(top),
                left: round4(left),
                bottom: round4(bottom),
                right: round4(right),
                confidence: round4(conf),
                input_tokens: input_tokens_list[bi],
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn insert_ln(map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize, dev: &Device) -> Result<()> {
        map.insert(format!("{prefix}.weight"), Tensor::ones(dim, DType::F32, dev)?);
        map.insert(format!("{prefix}.bias"), Tensor::zeros(dim, DType::F32, dev)?);
        Ok(())
    }

    fn insert_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        in_d: usize,
        out_d: usize,
        fill_w: f32,
        fill_b: f32,
        dev: &Device,
    ) -> Result<()> {
        map.insert(
            format!("{prefix}.weight"),
            Tensor::full(fill_w, (out_d, in_d), dev)?,
        );
        map.insert(format!("{prefix}.bias"), Tensor::full(fill_b, out_d, dev)?);
        Ok(())
    }

    fn insert_ln_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        in_d: usize,
        out_d: usize,
        fill_w: f32,
        fill_b: f32,
        dev: &Device,
    ) -> Result<()> {
        insert_ln(map, &format!("{prefix}.0"), in_d, dev)?;
        insert_linear(map, &format!("{prefix}.1"), in_d, out_d, fill_w, fill_b, dev)?;
        Ok(())
    }

    fn insert_mha(map: &mut HashMap<String, Tensor>, prefix: &str, d: usize, dev: &Device) -> Result<()> {
        map.insert(
            format!("{prefix}.in_proj_weight"),
            Tensor::full(0.01_f32, (3 * d, d), dev)?,
        );
        map.insert(
            format!("{prefix}.in_proj_bias"),
            Tensor::zeros(3 * d, DType::F32, dev)?,
        );
        insert_linear(map, &format!("{prefix}.out_proj"), d, d, 0.01, 0.0, dev)?;
        Ok(())
    }

    fn insert_ffn(map: &mut HashMap<String, Tensor>, prefix: &str, d: usize, dev: &Device) -> Result<()> {
        insert_ln(map, &format!("{prefix}.0"), d, dev)?;
        insert_linear(map, &format!("{prefix}.1"), d, 2 * d, 0.01, 0.0, dev)?;
        insert_linear(map, &format!("{prefix}.3"), 2 * d, d, 0.01, 0.0, dev)?;
        Ok(())
    }

    fn insert_sepconv(map: &mut HashMap<String, Tensor>, prefix: &str, d: usize, dev: &Device) -> Result<()> {
        map.insert(format!("{prefix}.dw.weight"), Tensor::zeros((d, 1, 3, 3), DType::F32, dev)?);
        map.insert(format!("{prefix}.dw.bias"), Tensor::zeros(d, DType::F32, dev)?);
        insert_ln(map, &format!("{prefix}.gn"), d, dev)?;
        map.insert(format!("{prefix}.pw1.weight"), Tensor::zeros((2 * d, d, 1, 1), DType::F32, dev)?);
        map.insert(format!("{prefix}.pw1.bias"), Tensor::zeros(2 * d, DType::F32, dev)?);
        map.insert(format!("{prefix}.pw2.weight"), Tensor::zeros((d, 2 * d, 1, 1), DType::F32, dev)?);
        map.insert(format!("{prefix}.pw2.bias"), Tensor::zeros(d, DType::F32, dev)?);
        Ok(())
    }

    fn build_synthetic_box_tensors(
        vis_dim: usize,
        text_dim: usize,
        d: usize,
        with_cross_ref: bool,
        cross_ref_conf_bias: f32,
        q_raw_bias: f32,
        dev: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut m = HashMap::new();
        insert_ln_linear(&mut m, "vis_proj", vis_dim, d, 0.02, 0.0, dev)?;
        m.insert("vis_raw_proj.weight".into(), Tensor::full(0.01_f32, (d, vis_dim), dev)?);
        insert_linear(&mut m, "mag_proj", 1, d, 0.01, 0.0, dev)?;
        insert_ln_linear(&mut m, "ctx_proj", text_dim, d, 0.02, 0.0, dev)?;
        insert_ln_linear(&mut m, "q_proj", text_dim, d, 0.02, 0.0, dev)?;
        insert_ln_linear(&mut m, "q_raw_proj", text_dim, d, 0.05, q_raw_bias, dev)?;
        insert_linear(&mut m, "coord_proj.0", 4, d, 0.01, 0.0, dev)?;
        insert_linear(&mut m, "coord_proj.2", d, d, 0.01, 0.0, dev)?;
        insert_linear(&mut m, "align_v", d, d, 0.02, 0.0, dev)?;
        insert_linear(&mut m, "align_q", d, d, 0.02, 0.0, dev)?;
        m.insert("align_bias".into(), Tensor::new(0.0_f32, dev)?);

        insert_mha(&mut m, "xattn1", d, dev)?;
        insert_ln(&mut m, "xnorm1", d, dev)?;
        insert_ffn(&mut m, "xffn1", d, dev)?;
        insert_mha(&mut m, "v_sattn", d, dev)?;
        insert_ln(&mut m, "v_snorm", d, dev)?;
        insert_ffn(&mut m, "v_sffn", d, dev)?;
        insert_mha(&mut m, "xattn2", d, dev)?;
        insert_ln(&mut m, "xnorm2", d, dev)?;
        insert_ffn(&mut m, "xffn2", d, dev)?;

        insert_linear(&mut m, "q_film", d, 2 * d, 0.01, 0.0, dev)?;
        insert_sepconv(&mut m, "conv1", d, dev)?;
        insert_sepconv(&mut m, "conv2", d, dev)?;

        let half_d = d / 2;
        m.insert("mask_head.0.weight".into(), Tensor::zeros((half_d, d + 1, 3, 3), DType::F32, dev)?);
        m.insert("mask_head.0.bias".into(), Tensor::zeros(half_d, DType::F32, dev)?);
        insert_ln(&mut m, "mask_head.1", half_d, dev)?;
        m.insert("mask_head.3.weight".into(), Tensor::zeros((1, half_d, 1, 1), DType::F32, dev)?);
        m.insert("mask_head.3.bias".into(), Tensor::zeros(1, DType::F32, dev)?);

        let edge_in = 3 * d + 2;
        insert_ln(&mut m, "y_head.0", edge_in, dev)?;
        insert_linear(&mut m, "y_head.1", edge_in, d, 0.01, 0.0, dev)?;
        insert_linear(&mut m, "y_head.3", d, 4, 0.01, 0.0, dev)?;
        insert_ln(&mut m, "x_head.0", edge_in, dev)?;
        insert_linear(&mut m, "x_head.1", edge_in, d, 0.01, 0.0, dev)?;
        insert_linear(&mut m, "x_head.3", d, 4, 0.01, 0.0, dev)?;

        let conf_in = 2 * d + 10;
        insert_ln(&mut m, "conf_head.0", conf_in, dev)?;
        insert_linear(&mut m, "conf_head.1", conf_in, d, 0.01, 0.0, dev)?;
        insert_linear(&mut m, "conf_head.3", d, 1, 0.01, 0.0, dev)?;

        if with_cross_ref {
            m.insert(
                "cross_ref.sim_proj.0.weight".into(),
                Tensor::full(0.05_f32, (d, 4, 3, 3), dev)?,
            );
            m.insert("cross_ref.sim_proj.0.bias".into(), Tensor::zeros(d, DType::F32, dev)?);
            insert_ln(&mut m, "cross_ref.sim_proj.1", d, dev)?;
            // Zero-initialized residual projections -> exact identity at initialization
            m.insert(
                "cross_ref.sim_proj.3.weight".into(),
                Tensor::zeros((d, d, 1, 1), DType::F32, dev)?,
            );
            m.insert("cross_ref.sim_proj.3.bias".into(), Tensor::zeros(d, DType::F32, dev)?);
            m.insert("cross_ref.align_w".into(), Tensor::zeros(4, DType::F32, dev)?);
            m.insert("cross_ref.align_b".into(), Tensor::new(0.0_f32, dev)?);
            insert_linear(&mut m, "cross_ref.conf_delta.0", 4, d, 0.05, 0.0, dev)?;
            insert_linear(
                &mut m,
                "cross_ref.conf_delta.2",
                d,
                1,
                0.0,
                cross_ref_conf_bias,
                dev,
            )?;
        }
        Ok(m)
    }

    #[test]
    fn cross_ref_maps_exact_math_and_lower_median() -> Result<()> {
        let dev = Device::Cpu;
        // 4 scene patches (2x2) in R^2; 4 exemplar patches so top-3 != mean.
        let vis_scene = Tensor::from_vec(
            vec![
                1.0_f32, 0.0, // cos with ref: [1.0, 0.8, 0.6, 0.0] -> max=1.0, top3=0.8, mean=0.6
                0.0, 1.0, // cos with ref: [0.0, 0.6, 0.8, 1.0] -> max=1.0, top3=0.8, mean=0.6
                0.6, 0.8, // cos with ref: [0.6, 0.96, 1.0, 0.8] -> max=1.0, top3=0.92, mean=0.84
                -1.0, 0.0, // cos with ref: [-1.0, -0.8, -0.6, 0.0] -> max=0.0, top3=-0.4666667, mean=-0.6
            ],
            (4, 2),
            &dev,
        )?;
        let vis_ref = Tensor::from_vec(
            vec![1.0_f32, 0.0, 0.8, 0.6, 0.6, 0.8, 0.0, 1.0],
            (4, 2),
            &dev,
        )?;

        let (sim_map, sim_stats) = compute_cross_ref_maps(&vis_scene, &vis_ref, 2, 2, &dev)?;
        assert_eq!(sim_map.dims(), &[4, 2, 2]);
        assert_eq!(sim_stats.dims(), &[4]);

        let ch0: Vec<f32> = sim_map.narrow(0, 0, 1)?.flatten_all()?.to_vec1()?; // sim_max
        let ch1: Vec<f32> = sim_map.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?; // sim_top3
        let ch2: Vec<f32> = sim_map.narrow(0, 2, 1)?.flatten_all()?.to_vec1()?; // sim_mean
        let ch3: Vec<f32> = sim_map.narrow(0, 3, 1)?.flatten_all()?.to_vec1()?; // sim_z

        assert!((ch0[0] - 1.0).abs() < 1e-5);
        assert!((ch0[3] - 0.0).abs() < 1e-5);
        assert!((ch1[2] - ((1.0 + 0.96 + 0.8) / 3.0)).abs() < 1e-5);
        assert!((ch2[0] - 0.6).abs() < 1e-5);

        // sim_max = [1, 1, 1, 0] -> mean=0.75, unbiased=False std=sqrt(3/16)=0.4330127
        let expected_std = (3.0_f64 / 16.0).sqrt() as f32;
        assert!((ch3[0] - (0.25 / expected_std)).abs() < 1e-4);
        assert!((ch3[3] - (-0.75 / expected_std)).abs() < 1e-4);

        // sorted sim_max = [0, 1, 1, 1] -> lower_median = sorted[(4-1)/2] = sorted[1] = 1.0
        let stats: Vec<f32> = sim_stats.to_vec1()?;
        assert!((stats[0] - 1.0).abs() < 1e-5);
        assert!((stats[1] - ((1.0 + 0.96 + 0.8) / 3.0)).abs() < 1e-5);
        assert!((stats[2] - (0.25 / expected_std)).abs() < 1e-4);
        assert!((stats[3] - 0.0).abs() < 1e-5, "lower median delta should be 0.0, got {}", stats[3]);
        Ok(())
    }

    #[test]
    fn spatial_box_head_v25_zero_init_identity_conf_delta_and_q_raw_slice() -> Result<()> {
        let dev = Device::Cpu;
        let (vis_dim, text_dim, d) = (8, 8, 16);
        let vis_scene = Tensor::full(0.25_f32, (4, vis_dim), &dev)?;
        let vis_ref = Tensor::full(0.5_f32, (3, vis_dim), &dev)?;
        let ctx_vis = Tensor::full(0.1_f32, (4, text_dim), &dev)?;
        let q_text = Tensor::full(0.2_f32, (2, text_dim), &dev)?;
        let q_raw = Tensor::full(0.3_f32, (2, text_dim), &dev)?;

        // 1. v2 checkpoint (no cross_ref keys) loads cleanly with has_cross_ref() == false
        let v2_map = build_synthetic_box_tensors(vis_dim, text_dim, d, false, 0.0, 0.0, &dev)?;
        let v2_head = SpatialBoxHead::load(
            vis_dim,
            text_dim,
            d,
            2,
            VarBuilder::from_tensors(v2_map, DType::F32, &dev),
            &dev,
        )?;
        assert!(!v2_head.has_cross_ref());
        let v2_pred = v2_head.forward_single(&vis_scene, 2, 2, &ctx_vis, 2, 2, &q_text, Some(&q_raw), 10)?;

        // 2. Zero-init v2.5 checkpoint matches v2 bit-identically even when exemplar patches are passed
        let v25_zero_map = build_synthetic_box_tensors(vis_dim, text_dim, d, true, 0.0, 0.0, &dev)?;
        let v25_zero_head = SpatialBoxHead::load(
            vis_dim,
            text_dim,
            d,
            2,
            VarBuilder::from_tensors(v25_zero_map, DType::F32, &dev),
            &dev,
        )?;
        assert!(v25_zero_head.has_cross_ref());
        let v25_zero_pred = v25_zero_head.forward_single_with_cross_ref(
            &vis_scene,
            2,
            2,
            &ctx_vis,
            2,
            2,
            &q_text,
            Some(&q_raw),
            Some(&vis_ref),
            0,
            10,
        )?;
        assert_eq!(v2_pred.top, v25_zero_pred.top);
        assert_eq!(v2_pred.left, v25_zero_pred.left);
        assert_eq!(v2_pred.bottom, v25_zero_pred.bottom);
        assert_eq!(v2_pred.right, v25_zero_pred.right);
        assert_eq!(v2_pred.confidence, v25_zero_pred.confidence);

        // 3. Negative conf_delta suppresses confidence on exemplar-conditioned forward pass only
        let v25_neg_map = build_synthetic_box_tensors(vis_dim, text_dim, d, true, -2.5, 0.0, &dev)?;
        let v25_neg_head = SpatialBoxHead::load(
            vis_dim,
            text_dim,
            d,
            2,
            VarBuilder::from_tensors(v25_neg_map, DType::F32, &dev),
            &dev,
        )?;
        let single_no_ref = v25_neg_head.forward_single(&vis_scene, 2, 2, &ctx_vis, 2, 2, &q_text, Some(&q_raw), 10)?;
        let with_ref_suppressed = v25_neg_head.forward_single_with_cross_ref(
            &vis_scene,
            2,
            2,
            &ctx_vis,
            2,
            2,
            &q_text,
            Some(&q_raw),
            Some(&vis_ref),
            0,
            10,
        )?;
        assert_eq!(single_no_ref.confidence, v2_pred.confidence);
        assert!(
            with_ref_suppressed.confidence < single_no_ref.confidence - 0.2,
            "expected negative conf_delta to lower confidence: {} vs {}",
            with_ref_suppressed.confidence,
            single_no_ref.confidence
        );

        // 4. q_ref_len > 0 runs cleanly with large q_raw_proj bias strictly on the q_text tail
        let bias_map = build_synthetic_box_tensors(vis_dim, text_dim, d, true, 0.0, 1.5, &dev)?;
        let bias_head = SpatialBoxHead::load(
            vis_dim,
            text_dim,
            d,
            2,
            VarBuilder::from_tensors(bias_map, DType::F32, &dev),
            &dev,
        )?;
        let q_with_ref = Tensor::full(0.2_f32, (5, text_dim), &dev)?; // 3 ref tokens + 2 text tokens
        let pred_ref_slice = bias_head.forward_single_with_cross_ref(
            &vis_scene,
            2,
            2,
            &ctx_vis,
            2,
            2,
            &q_with_ref,
            Some(&q_raw),
            Some(&vis_ref),
            3,
            15,
        )?;
        assert!(pred_ref_slice.top.is_finite() && pred_ref_slice.confidence.is_finite());
        Ok(())
    }

    #[test]
    fn gpu_static_feats_matches_bessel_reference_and_reuses_cleanly() -> Result<()> {
        let dev = Device::Cpu;
        let (vis_dim, text_dim, d) = (8, 8, 16);
        let tmap = build_synthetic_box_tensors(vis_dim, text_dim, d, false, 0.0, 0.0, &dev)?;
        let head = SpatialBoxHead::load(
            vis_dim,
            text_dim,
            d,
            2,
            VarBuilder::from_tensors(tmap, DType::F32, &dev),
            &dev,
        )?;
        let vis_data: Vec<f32> = (0..(4 * vis_dim))
            .map(|i| ((i as f32) * 0.13).sin() * (1.0 + (i / vis_dim) as f32))
            .collect();
        let vis_scene = Tensor::from_vec(vis_data, (4, vis_dim), &dev)?;
        let ctx_vis = Tensor::full(0.25_f32, (4, text_dim), &dev)?;
        let q1 = Tensor::full(0.1_f32, (2, text_dim), &dev)?;
        let q2 = Tensor::full(-0.2_f32, (3, text_dim), &dev)?;

        let sf = head.prepare_image_static_feats(&vis_scene, 2, 2)?;
        let p1_sf = head.forward_single_with_static_feats(&sf, &ctx_vis, 2, 2, &q1, Some(&q1), None, 0, 10)?;
        let p1_direct = head.forward_single(&vis_scene, 2, 2, &ctx_vis, 2, 2, &q1, Some(&q1), 10)?;
        let p2_sf = head.forward_single_with_static_feats(&sf, &ctx_vis, 2, 2, &q2, Some(&q2), None, 0, 11)?;
        let p2_direct = head.forward_single(&vis_scene, 2, 2, &ctx_vis, 2, 2, &q2, Some(&q2), 11)?;

        assert!((p1_sf.top - p1_direct.top).abs() < 1e-6);
        assert!((p1_sf.confidence - p1_direct.confidence).abs() < 1e-6);
        assert!((p2_sf.left - p2_direct.left).abs() < 1e-6);
        assert!((p2_sf.confidence - p2_direct.confidence).abs() < 1e-6);

        // Verify batched forward_batch_with_static_feats with unequal query lengths (Lq=2 vs Lq=3)
        // matches individual forward_single calls within 1e-5.
        let batch_preds = head.forward_batch_with_static_feats(
            &sf,
            &[ctx_vis.clone(), ctx_vis],
            2,
            2,
            &[q1.clone(), q2.clone()],
            &[Some(q1), Some(q2)],
            &[10, 11],
        )?;
        assert_eq!(batch_preds.len(), 2);
        for (bp, sp) in batch_preds.iter().zip([p1_direct, p2_direct].iter()) {
            assert!((bp.top - sp.top).abs() < 1e-5, "top: {} vs {}", bp.top, sp.top);
            assert!((bp.left - sp.left).abs() < 1e-5, "left: {} vs {}", bp.left, sp.left);
            assert!((bp.bottom - sp.bottom).abs() < 1e-5, "bot: {} vs {}", bp.bottom, sp.bottom);
            assert!((bp.right - sp.right).abs() < 1e-5, "right: {} vs {}", bp.right, sp.right);
            assert!((bp.confidence - sp.confidence).abs() < 1e-5, "conf: {} vs {}", bp.confidence, sp.confidence);
        }
        Ok(())
    }

    #[test]
    fn sep_conv2d_matches_grouped_conv_reference() -> Result<()> {
        let dev = Device::Cpu;
        let dim = 16usize;
        let det = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i as f32) * 0.29 + seed).sin()) * 0.4)
                .collect()
        };
        for dilation in [1usize, 2usize] {
            let dw_w = Tensor::from_vec(det(dim * 9, 1.0 + dilation as f32), (dim, 1, 3, 3), &dev)?;
            let dw_b = Tensor::from_vec(det(dim, 2.0), dim, &dev)?;
            let gn_w = Tensor::from_vec(det(dim, 3.0), dim, &dev)?;
            let gn_b = Tensor::from_vec(det(dim, 4.0), dim, &dev)?;
            let pw1_w = Tensor::from_vec(det(dim * 2 * dim, 5.0), (dim * 2, dim, 1, 1), &dev)?;
            let pw1_b = Tensor::from_vec(det(dim * 2, 6.0), dim * 2, &dev)?;
            let pw2_w = Tensor::from_vec(det(dim * dim * 2, 7.0), (dim, dim * 2, 1, 1), &dev)?;
            let pw2_b = Tensor::from_vec(det(dim, 8.0), dim, &dev)?;

            let mut tensors = HashMap::new();
            tensors.insert("dw.weight".to_string(), dw_w.clone());
            tensors.insert("dw.bias".to_string(), dw_b.clone());
            tensors.insert("gn.weight".to_string(), gn_w.clone());
            tensors.insert("gn.bias".to_string(), gn_b.clone());
            tensors.insert("pw1.weight".to_string(), pw1_w.clone());
            tensors.insert("pw1.bias".to_string(), pw1_b.clone());
            tensors.insert("pw2.weight".to_string(), pw2_w.clone());
            tensors.insert("pw2.bias".to_string(), pw2_b.clone());
            let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
            let block = SepConv2dBlock::load(dim, dilation, vb.clone())?;
            let gn_ref = GroupNorm::load(8, dim, 1e-5, vb.pp("gn"))?;

            for b in [1usize, 3usize] {
                let x = Tensor::from_vec(det(b * dim * 7 * 9, 9.0 + b as f32), (b, dim, 7, 9), &dev)?;
                let fast = block.forward(&x)?;
                let h_ref = x
                    .conv2d(&dw_w, dilation, 1, dilation, dim)?
                    .broadcast_add(&dw_b.reshape((1, dim, 1, 1))?)?;
                let h_ref = gn_ref.forward(&h_ref)?;
                let h_ref = h_ref
                    .conv2d(&pw1_w, 0, 1, 1, 1)?
                    .broadcast_add(&pw1_b.reshape((1, dim * 2, 1, 1))?)?
                    .gelu_erf()?;
                let h_ref = h_ref
                    .conv2d(&pw2_w, 0, 1, 1, 1)?
                    .broadcast_add(&pw2_b.reshape((1, dim, 1, 1))?)?;
                let expected = (&x + &h_ref)?;
                let max_diff = (&fast - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    max_diff < 1e-5,
                    "SepConv2dBlock parity failed (dilation={dilation}, b={b}): max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }
}
