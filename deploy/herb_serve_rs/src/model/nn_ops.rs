//! Shared neural-network primitives for Herb multimodal modules (LayerNorm, GroupNorm, SDPA, pooling/interpolation).

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{ops, Linear, Module, VarBuilder};

/// Affine LayerNorm computed in FP32 and cast back to input dtype (matches PyTorch `nn.LayerNorm`).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn load(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?.contiguous()?;
        let bias = vb.get(dim, "bias")?.contiguous()?;
        Ok(Self { weight, bias, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        // Fast path: single fused kernel on CUDA, Metal, and rayon CPU (all accumulate stats in FP32).
        if orig_dtype == self.weight.dtype()
            && orig_dtype == self.bias.dtype()
            && matches!(orig_dtype, DType::F32 | DType::F16 | DType::BF16)
        {
            return ops::layer_norm(&x.contiguous()?, &self.weight, &self.bias, self.eps as f32);
        }
        let x32 = x.to_dtype(DType::F32)?;
        let mean = x32.mean_keepdim(D::Minus1)?;
        let diff = x32.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.sqrt()?.recip()?;
        let normed = diff.broadcast_mul(&inv_std)?;
        let w = self.weight.to_dtype(DType::F32)?;
        let b = self.bias.to_dtype(DType::F32)?;
        let out = normed.broadcast_mul(&w)?.broadcast_add(&b)?;
        out.to_dtype(orig_dtype)
    }
}

/// Unparameterized FP32 LayerNorm along the last dimension (`F.layer_norm(x.float(), (D,))`).
pub fn layer_norm_unparam(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let mean = x32.mean_keepdim(D::Minus1)?;
    let diff = x32.broadcast_sub(&mean)?;
    let var = diff.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_std = (var + eps)?.sqrt()?.recip()?;
    diff.broadcast_mul(&inv_std)?.to_dtype(orig_dtype)
}

/// Exact PyTorch `nn.GroupNorm(num_groups, num_channels, eps=1e-5)` on `[N, C, H, W]` FP32 tensors.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub num_groups: usize,
    pub num_channels: usize,
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl GroupNorm {
    pub fn load(num_groups: usize, num_channels: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(num_channels, "weight")?;
        let bias = vb.get(num_channels, "bias")?;
        Ok(Self {
            num_groups,
            num_channels,
            weight,
            bias,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let (n, c, h, w) = x.dims4()?;
        let g = self.num_groups;
        let cpg = c / g;
        let x32 = x.to_dtype(DType::F32)?;
        let xg = x32.reshape((n, g, cpg * h * w))?;
        let mean = xg.mean_keepdim(D::Minus1)?;
        let diff = xg.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.sqrt()?.recip()?;
        let normed = diff.broadcast_mul(&inv_std)?.reshape((n, c, h, w))?;
        let wt = self.weight.to_dtype(DType::F32)?.reshape((1, c, 1, 1))?;
        let bs = self.bias.to_dtype(DType::F32)?.reshape((1, c, 1, 1))?;
        normed
            .broadcast_mul(&wt)?
            .broadcast_add(&bs)?
            .to_dtype(orig_dtype)
    }
}

/// Standard `Linear` with bias loaded from `vb`.
pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    candle_nn::linear(in_dim, out_dim, vb)
}

/// Standard `Linear` without bias loaded from `vb`.
pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    candle_nn::linear_no_bias(in_dim, out_dim, vb)
}

/// Load `Linear` with bias when `bias` tensor is present in `vb`, otherwise `linear_no_bias`.
pub fn linear_optional_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    if vb.contains_tensor("bias") {
        candle_nn::linear(in_dim, out_dim, vb)
    } else {
        candle_nn::linear_no_bias(in_dim, out_dim, vb)
    }
}

/// Dense multi-head scaled dot-product attention with FP32 softmax stability.
/// `q`: `[B, H, Lq, Dh]`, `k`: `[B, H, Lk, Dh]`, `v`: `[B, H, Lk, Dh]`.
/// Optional `key_pad_mask`: `[B, Lk]` where `1.0` = valid and `0.0` = masked out (or pass `None`).
pub fn sdpa_dense(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let orig_dtype = q.dtype();
    let kt = k.transpose(2, 3)?.contiguous()?;
    let mut scores = if orig_dtype == DType::F16 {
        // Pre-scale Q before FP16 matmul so pre-scale dot products >65504 cannot overflow to inf/NaN.
        let q_scaled = (q.contiguous()? * scale)?;
        q_scaled.matmul(&kt)?.to_dtype(DType::F32)?
    } else {
        (q.contiguous()?.matmul(&kt)?.to_dtype(DType::F32)? * scale)?
    };
    if let Some(m) = additive_mask {
        scores = scores.broadcast_add(m)?;
    }
    let probs = {
        let probs_f32 = ops::softmax_last_dim(&scores)?;
        drop(scores);
        probs_f32.to_dtype(orig_dtype)?
    };
    probs.matmul(&v.contiguous()?)
}

/// Convert boolean `key_pad` slices (`true` = padded/invalid) into `[B, 1, 1, Lk]` additive FP32 mask (`0.0` valid, `-1e9` padded).
/// Returns `None` if no positions are padded.
pub fn key_pad_to_additive_mask(
    valid_lens: &[usize],
    max_len: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    if valid_lens.iter().all(|&l| l >= max_len) {
        return Ok(None);
    }
    let b_sz = valid_lens.len();
    let mut mask = vec![0.0_f32; b_sz * max_len];
    for (b, &vlen) in valid_lens.iter().enumerate() {
        for j in vlen..max_len {
            mask[b * max_len + j] = -1e9_f32;
        }
    }
    Ok(Some(Tensor::from_vec(mask, (b_sz, 1, 1, max_len), device)?))
}

/// L2-normalize along the last dimension with `eps` clamp (`F.normalize(x, dim=-1, eps=eps)`).
pub fn l2_normalize_last_dim(x: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(eps, f64::INFINITY)?;
    x.broadcast_div(&norm)
}

/// Exact PyTorch `F.adaptive_avg_pool2d` on `[C, H, W]` FP32 tensor -> `[C, oh, ow]`.
pub fn adaptive_avg_pool2d_chw(x: &Tensor, oh: usize, ow: usize) -> Result<Tensor> {
    let (c, ih, iw) = x.dims3()?;
    let dev = x.device();

    let mut wy_vec = vec![0.0_f32; oh * ih];
    for i in 0..oh {
        let start = (i * ih) / oh;
        let end = (((i + 1) * ih + oh - 1) / oh).min(ih);
        let cnt = (end.saturating_sub(start)).max(1) as f32;
        let inv = 1.0 / cnt;
        for r in start..end {
            wy_vec[i * ih + r] = inv;
        }
    }
    let mut wx_vec = vec![0.0_f32; iw * ow];
    for j in 0..ow {
        let start = (j * iw) / ow;
        let end = (((j + 1) * iw + ow - 1) / ow).min(iw);
        let cnt = (end.saturating_sub(start)).max(1) as f32;
        let inv = 1.0 / cnt;
        for col in start..end {
            wx_vec[col * ow + j] = inv;
        }
    }

    let wy = Tensor::from_vec(wy_vec, (oh, ih), dev)?;
    let wx = Tensor::from_vec(wx_vec, (iw, ow), dev)?;

    // [C, ih, iw] -> apply wy on H: reshape [C, ih, iw] -> transpose/matmul
    // Step 1: [C, oh, iw] = wy.broadcast_matmul(x)
    let x_f = x.to_dtype(DType::F32)?.contiguous()?;
    let wy_b = wy.unsqueeze(0)?.broadcast_as((c, oh, ih))?.contiguous()?;
    let tmp = wy_b.matmul(&x_f)?; // [C, oh, iw]
    let wx_b = wx.unsqueeze(0)?.broadcast_as((c, iw, ow))?.contiguous()?;
    tmp.matmul(&wx_b) // [C, oh, ow]
}

fn bilinear_1d_weights(in_len: usize, out_len: usize) -> Vec<f32> {
    let mut mat = vec![0.0_f32; out_len * in_len];
    if in_len == 1 {
        for o in 0..out_len {
            mat[o] = 1.0;
        }
        return mat;
    }
    let scale = (in_len as f64) / (out_len as f64);
    let max_idx = (in_len - 1) as f64;
    for o in 0..out_len {
        let src = ((o as f64 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
        let i0 = (src.floor() as usize).min(in_len - 1);
        let i1 = (i0 + 1).min(in_len - 1);
        let w1 = (src - (i0 as f64)) as f32;
        let w0 = 1.0 - w1;
        mat[o * in_len + i0] += w0;
        mat[o * in_len + i1] += w1;
    }
    mat
}

/// Exact PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)` on `[C, H, W]` FP32 tensor -> `[C, out_h, out_w]`.
pub fn interpolate_bilinear_2d_chw(x: &Tensor, out_h: usize, out_w: usize) -> Result<Tensor> {
    let (c, ih, iw) = x.dims3()?;
    if ih == out_h && iw == out_w {
        return x.to_dtype(DType::F32);
    }
    let dev = x.device();
    let wy_vec = bilinear_1d_weights(ih, out_h); // [out_h, ih]
    let wx_raw = bilinear_1d_weights(iw, out_w); // [out_w, iw]
    // Transpose wx to [iw, out_w]
    let mut wx_t = vec![0.0_f32; iw * out_w];
    for o in 0..out_w {
        for i in 0..iw {
            wx_t[i * out_w + o] = wx_raw[o * iw + i];
        }
    }
    let wy = Tensor::from_vec(wy_vec, (out_h, ih), dev)?
        .unsqueeze(0)?
        .broadcast_as((c, out_h, ih))?
        .contiguous()?;
    let wx = Tensor::from_vec(wx_t, (iw, out_w), dev)?
        .unsqueeze(0)?
        .broadcast_as((c, iw, out_w))?
        .contiguous()?;
    let x_f = x.to_dtype(DType::F32)?.contiguous()?;
    wy.matmul(&x_f)?.matmul(&wx)
}

/// Exact PyTorch `F.interpolate(..., mode="linear", align_corners=False)` on `[T, D]` FP32 tensor -> `[out_t, D]`.
pub fn interpolate_linear_1d_td(x: &Tensor, out_t: usize) -> Result<Tensor> {
    let (in_t, _d) = x.dims2()?;
    if in_t == out_t {
        return x.to_dtype(DType::F32);
    }
    let w = Tensor::from_vec(bilinear_1d_weights(in_t, out_t), (out_t, in_t), x.device())?;
    w.matmul(&x.to_dtype(DType::F32)?.contiguous()?)
}

/// Helper to apply a 2-layer `LN -> Linear` Sequential block.
#[derive(Debug, Clone)]
pub struct LnLinear {
    pub ln: LayerNorm,
    pub proj: Linear,
}

impl LnLinear {
    pub fn load(in_dim: usize, out_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let ln = LayerNorm::load(in_dim, eps, vb.pp("0"))?;
        let proj = linear(in_dim, out_dim, vb.pp("1"))?;
        Ok(Self { ln, proj })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.proj.forward(&self.ln.forward(x)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdpa_dense_f16_prescale_avoids_overflow_nan() -> Result<()> {
        let dev = Device::Cpu;
        let (b_sz, heads, seq_len, head_dim) = (1, 2, 4, 64);
        let scale = (head_dim as f64).powf(-0.5);
        // Unscaled dot product = 64 * 40 * 40 = 102_400 > FP16 max (65504); pre-scaled is 12_800 (finite).
        let q = Tensor::full(40.0f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;
        let k = Tensor::full(40.0f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;
        let v = Tensor::full(2.25f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;
        let out = sdpa_dense(&q, &k, &v, None, scale)?;
        assert_eq!(out.dtype(), DType::F16);
        let vals = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (idx, &val) in vals.iter().enumerate() {
            assert!(val.is_finite() && (val - 2.25).abs() < 1e-2, "sdpa idx {idx}: {val}");
        }
        Ok(())
    }
}
