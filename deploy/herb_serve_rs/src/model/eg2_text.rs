//! M1 core building blocks for `HerbEmbeddingGemma2` (`google/embeddinggemma-2`) in Candle:
//!
//! - `tiled_sdpa_mqa`: online-softmax tiled FP32-accumulated SDPA for `head_dim=512` MQA full-attention
//!   layers (`candle-flash-attn 0.11.1` only compiles kernels up to `head_dim=256`). Keeps attention
//!   scratch memory `O(q_block * kv_block)` (`< 8 MiB` at `32K` tokens vs `16 GiB` naive dense scores).
//! - `Eg2RmsNorm`, `Eg2QkNorm`, `Eg2LayerNormQuad`: Gemma-style FP32 RMSNorm (with explicit
//!   `unit_offset` parameterization), QK-norm (`hd=256` sliding / `hd=512` full), 4-norm layer block,
//!   and `layer_scalar` application.
//! - `PleModelProjection` & `PleLayerBlock`: Per-Layer Embeddings (`language_model.ple.*` +
//!   `language_model.layers.*.ple_block.*`).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Tensor, D};
use candle_nn::{linear_no_bias, Linear, Module, VarBuilder};

/// Gemma/EG2 RMSNorm computed in FP32 with explicit `unit_offset` (`w` vs `1 + w`) support.
#[derive(Debug, Clone)]
pub struct Eg2RmsNorm {
    pub weight: Tensor,
    pub eps: f64,
    pub unit_offset: bool,
}

impl Eg2RmsNorm {
    pub fn load(dim: usize, eps: f64, unit_offset: bool, vb: VarBuilder) -> Result<Self> {
        let weight = vb
            .get(dim, "weight")
            .context("loading Eg2RmsNorm weight")?
            .contiguous()?;
        Ok(Self {
            weight,
            eps,
            unit_offset,
        })
    }

    pub fn from_tensor(weight: Tensor, eps: f64, unit_offset: bool) -> Self {
        Self {
            weight,
            eps,
            unit_offset,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let mean_sq = x32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x32.broadcast_mul(&inv_rms)?;
        let mut w32 = self.weight.to_dtype(DType::F32)?;
        if self.unit_offset {
            w32 = (w32 + 1.0_f64)?;
        }
        Ok(normed.broadcast_mul(&w32)?.to_dtype(orig_dtype)?)
    }
}

/// Per-head Q/K RMSNorm (`self_attn.q_norm`, `self_attn.k_norm`) on `[B, H, L, head_dim]`.
#[derive(Debug, Clone)]
pub struct Eg2QkNorm {
    pub q_norm: Eg2RmsNorm,
    pub k_norm: Eg2RmsNorm,
}

impl Eg2QkNorm {
    pub fn load(head_dim: usize, eps: f64, unit_offset: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q_norm: Eg2RmsNorm::load(head_dim, eps, unit_offset, vb.pp("q_norm"))
                .context("loading self_attn.q_norm")?,
            k_norm: Eg2RmsNorm::load(head_dim, eps, unit_offset, vb.pp("k_norm"))
                .context("loading self_attn.k_norm")?,
        })
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((self.q_norm.forward(q)?, self.k_norm.forward(k)?))
    }
}

/// Complete 4-norm + `layer_scalar` wrapper for a single EG2 text transformer block.
#[derive(Debug, Clone)]
pub struct Eg2LayerNormQuad {
    pub input_layernorm: Eg2RmsNorm,
    pub post_attention_layernorm: Eg2RmsNorm,
    pub pre_feedforward_layernorm: Eg2RmsNorm,
    pub post_feedforward_layernorm: Eg2RmsNorm,
    pub layer_scalar: Tensor, // [1] F32
}

impl Eg2LayerNormQuad {
    pub fn load(hidden_size: usize, eps: f64, unit_offset: bool, vb: VarBuilder) -> Result<Self> {
        let input_layernorm = Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("input_layernorm"))
            .context("loading input_layernorm")?;
        let post_attention_layernorm =
            Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("post_attention_layernorm"))
                .context("loading post_attention_layernorm")?;
        let pre_feedforward_layernorm =
            Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("pre_feedforward_layernorm"))
                .context("loading pre_feedforward_layernorm")?;
        let post_feedforward_layernorm =
            Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("post_feedforward_layernorm"))
                .context("loading post_feedforward_layernorm")?;
        let layer_scalar = vb
            .get(1, "layer_scalar")
            .context("loading layer_scalar")?
            .to_dtype(DType::F32)?
            .contiguous()?;
        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            layer_scalar,
        })
    }

    pub fn scale_output(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        Ok(x32
            .broadcast_mul(&self.layer_scalar)?
            .to_dtype(orig_dtype)?)
    }
}

/// Shared Per-Layer Embedding projection (`language_model.ple.*`):
/// maps `[B, L, H]` -> `[B, L, num_layers, per_layer_dim]`.
#[derive(Debug, Clone)]
pub struct PleModelProjection {
    pub proj: Linear,
    pub norm: Eg2RmsNorm,
    pub num_layers: usize,
    pub per_layer_dim: usize,
    pub input_scale: f64,
}

impl PleModelProjection {
    pub fn load(
        hidden_size: usize,
        num_layers: usize,
        per_layer_dim: usize,
        eps: f64,
        unit_offset: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let proj = linear_no_bias(
            hidden_size,
            num_layers * per_layer_dim,
            vb.pp("per_layer_model_projection"),
        )
        .context("loading language_model.ple.per_layer_model_projection")?;
        let norm = Eg2RmsNorm::load(per_layer_dim, eps, unit_offset, vb.pp("per_layer_projection_norm"))
            .context("loading language_model.ple.per_layer_projection_norm")?;
        Ok(Self {
            proj,
            norm,
            num_layers,
            per_layer_dim,
            input_scale: 1.0 / (hidden_size as f64).sqrt(),
        })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let (b, l, _h) = hidden_states
            .dims3()
            .context("PleModelProjection expects 3D [B, L, H]")?;
        let scaled = (hidden_states * self.input_scale)?;
        let projected = self
            .proj
            .forward(&scaled)?
            .reshape((b, l, self.num_layers, self.per_layer_dim))?;
        self.norm.forward(&projected)
    }

    pub fn slice_layer(projected: &Tensor, layer_idx: usize) -> Result<Tensor> {
        Ok(projected.narrow(2, layer_idx, 1)?.squeeze(2)?.contiguous()?)
    }
}

/// Per-layer gated PLE residual (`language_model.layers.{i}.ple_block.*`).
#[derive(Debug, Clone)]
pub struct PleLayerBlock {
    pub per_layer_input_gate: Linear,
    pub per_layer_projection: Linear,
    pub post_per_layer_input_norm: Eg2RmsNorm,
}

impl PleLayerBlock {
    pub fn load(
        hidden_size: usize,
        per_layer_dim: usize,
        eps: f64,
        unit_offset: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let per_layer_input_gate = linear_no_bias(
            hidden_size,
            per_layer_dim,
            vb.pp("per_layer_input_gate"),
        )
        .context("loading ple_block.per_layer_input_gate")?;
        let per_layer_projection = linear_no_bias(
            per_layer_dim,
            hidden_size,
            vb.pp("per_layer_projection"),
        )
        .context("loading ple_block.per_layer_projection")?;
        let post_per_layer_input_norm =
            Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("post_per_layer_input_norm"))
                .context("loading ple_block.post_per_layer_input_norm")?;
        Ok(Self {
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
        })
    }

    pub fn forward(&self, hidden_states: &Tensor, per_layer_input: &Tensor) -> Result<Tensor> {
        // Note: Exact GeLU variant (`gelu` tanh vs `gelu_erf`) & residual weight are locked in M1 parity harness.
        let gate = self.per_layer_input_gate.forward(hidden_states)?.gelu()?;
        let gated = gate.mul(per_layer_input)?;
        let proj = self.per_layer_projection.forward(&gated)?;
        let normed = self.post_per_layer_input_norm.forward(&proj)?;
        Ok((hidden_states + normed)?)
    }
}

fn expand_kv_block_for_mqa(kv_blk: &Tensor, num_heads: usize, num_kv_heads: usize) -> Result<Tensor> {
    if num_heads == num_kv_heads {
        return Ok(kv_blk.clone());
    }
    let groups = num_heads / num_kv_heads;
    let (b, h_kv, k_len, d) = kv_blk.dims4()?;
    Ok(kv_blk
        .unsqueeze(2)?
        .expand((b, h_kv, groups, k_len, d))?
        .reshape((b, num_heads, k_len, d))?
        .contiguous()?)
}

fn slice_mask_block(
    mask: &Tensor,
    qs: usize,
    q_len: usize,
    ks: usize,
    k_len: usize,
    total_q: usize,
    total_k: usize,
) -> Result<Tensor> {
    let (_mb, _mh, mq, mk) = mask
        .dims4()
        .context("additive_mask must be 4D [B_or_1, H_or_1, Lq_or_1, Lk_or_1]")?;
    let m_q = if mq == total_q && mq != q_len {
        mask.narrow(2, qs, q_len)?
    } else {
        mask.clone()
    };
    let m_qk = if mk == total_k && mk != k_len {
        m_q.narrow(3, ks, k_len)?
    } else {
        m_q
    };
    Ok(m_qk.to_dtype(DType::F32)?)
}

/// Online-softmax tiled SDPA computed in FP32 accumulation over `O(q_block * kv_block)` scratch.
///
/// Designed specifically for EG2's 4 full-attention MQA layers (`head_dim=512`, `num_kv_heads=1`),
/// avoiding both `candle-flash-attn` (`head_dim <= 256` cap) and `O(L^2)` 16 GiB score matrices at 32K.
pub fn tiled_sdpa_mqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
    scale: f64,
    q_block: usize,
    kv_block: usize,
) -> Result<Tensor> {
    let orig_dtype = q.dtype();
    let (b, num_heads, lq, head_dim) = q.dims4().context("q must be 4D [B, H, Lq, D]")?;
    let (bk, num_kv_heads, lk, dk) = k.dims4().context("k must be 4D [B, H_kv, Lk, D]")?;
    let (bv, hv, lv, dv) = v.dims4().context("v must be 4D [B, H_kv, Lk, D]")?;
    if bk != b || bv != b {
        bail!("Batch size mismatch q={b}, k={bk}, v={bv}");
    }
    if num_kv_heads == 0 || num_heads % num_kv_heads != 0 || hv != num_kv_heads {
        bail!("Invalid MQA/GQA heads q={num_heads}, k={num_kv_heads}, v={hv}");
    }
    if lk != lv || dk != head_dim || dv != head_dim {
        bail!("Shape mismatch k=({lk}, {dk}), v=({lv}, {dv}), q_head_dim={head_dim}");
    }
    if lq == 0 || lk == 0 {
        return Ok(Tensor::zeros((b, num_heads, lq, head_dim), orig_dtype, q.device())?);
    }

    let qb = q_block.max(1);
    let kb = kv_block.max(1);
    let mut q_outputs: Vec<Tensor> = Vec::with_capacity((lq + qb - 1) / qb);

    for qs in (0..lq).step_by(qb) {
        let q_len = (lq - qs).min(qb);
        let q_blk = q.narrow(2, qs, q_len)?.to_dtype(DType::F32)?.contiguous()?;

        let mut m_state: Option<Tensor> = None;
        let mut l_state: Option<Tensor> = None;
        let mut acc_state: Option<Tensor> = None;

        for ks in (0..lk).step_by(kb) {
            let k_len = (lk - ks).min(kb);
            let k_raw = k.narrow(2, ks, k_len)?.to_dtype(DType::F32)?;
            let v_raw = v.narrow(2, ks, k_len)?.to_dtype(DType::F32)?;
            let k_blk_t = expand_kv_block_for_mqa(&k_raw, num_heads, num_kv_heads)?
                .transpose(2, 3)?
                .contiguous()?;
            let v_blk = expand_kv_block_for_mqa(&v_raw, num_heads, num_kv_heads)?;

            let mut scores = (q_blk.matmul(&k_blk_t)? * scale)?;
            if let Some(mask) = additive_mask {
                let m_blk = slice_mask_block(mask, qs, q_len, ks, k_len, lq, lk)?;
                scores = scores.broadcast_add(&m_blk)?;
            }

            let block_max = scores.max_keepdim(D::Minus1)?;
            match (m_state.take(), l_state.take(), acc_state.take()) {
                (None, None, None) => {
                    let exp_scores = scores.broadcast_sub(&block_max)?.exp()?;
                    let l_blk = exp_scores.sum_keepdim(D::Minus1)?;
                    let acc_blk = exp_scores.matmul(&v_blk)?;
                    m_state = Some(block_max);
                    l_state = Some(l_blk);
                    acc_state = Some(acc_blk);
                }
                (Some(m_prev), Some(l_prev), Some(acc_prev)) => {
                    let m_new = m_prev.maximum(&block_max)?;
                    let exp_prev = (&m_prev - &m_new)?.exp()?;
                    let exp_scores = scores.broadcast_sub(&m_new)?.exp()?;
                    let l_new = (l_prev.broadcast_mul(&exp_prev)?
                        + exp_scores.sum_keepdim(D::Minus1)?)?;
                    let acc_new = (acc_prev.broadcast_mul(&exp_prev)?
                        + exp_scores.matmul(&v_blk)?)?;
                    m_state = Some(m_new);
                    l_state = Some(l_new);
                    acc_state = Some(acc_new);
                }
                _ => unreachable!("online softmax accumulators must stay synchronized"),
            }
        }

        let l_final = l_state.unwrap().clamp(1e-12, f64::INFINITY)?;
        let out_blk = acc_state
            .unwrap()
            .broadcast_div(&l_final)?
            .to_dtype(orig_dtype)?;
        q_outputs.push(out_blk);
    }

    if q_outputs.len() == 1 {
        Ok(q_outputs.into_iter().next().unwrap())
    } else {
        let refs: Vec<&Tensor> = q_outputs.iter().collect();
        Ok(Tensor::cat(&refs, 2)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};
    use candle_nn::{ops, VarBuilder};
    use std::collections::HashMap;

    fn naive_sdpa_mqa_ref(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        additive_mask: Option<&Tensor>,
        scale: f64,
    ) -> Result<Tensor> {
        let (_b, num_heads, _lq, _d) = q.dims4()?;
        let (_bk, num_kv_heads, _lk, _dk) = k.dims4()?;
        let k_exp = expand_kv_block_for_mqa(&k.to_dtype(DType::F32)?, num_heads, num_kv_heads)?;
        let v_exp = expand_kv_block_for_mqa(&v.to_dtype(DType::F32)?, num_heads, num_kv_heads)?;
        let mut scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k_exp.transpose(2, 3)?.contiguous()?)?
            * scale)?;
        if let Some(m) = additive_mask {
            scores = scores.broadcast_add(&m.to_dtype(DType::F32)?)?;
        }
        let probs = ops::softmax_last_dim(&scores)?;
        Ok(probs.matmul(&v_exp)?)
    }

    #[test]
    fn tiled_sdpa_mqa_matches_naive_dense_head_dim_512_masked_and_unmasked() -> Result<()> {
        let dev = Device::Cpu;
        let b = 2usize;
        let h = 4usize;
        let h_kv = 1usize; // EG2 full-attention layers (05, 11, 17, 23): MQA kv=1, hd=512
        let seq = 23usize;
        let hd = 512usize;
        let scale = (hd as f64).powf(-0.5);

        let q = Tensor::randn(0.0f32, 0.5, (b, h, seq, hd), &dev)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h_kv, seq, hd), &dev)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h_kv, seq, hd), &dev)?;

        // Unmasked parity across non-divisible tile sizes (q_block=6, kv_block=7)
        let ref_unmasked = naive_sdpa_mqa_ref(&q, &k, &v, None, scale)?;
        let tiled_unmasked = tiled_sdpa_mqa(&q, &k, &v, None, scale, 6, 7)?;
        let max_diff = (&ref_unmasked - &tiled_unmasked)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff < 1e-5, "unmasked MQA max_diff={max_diff} >= 1e-5");

        // Masked padding parity ([B, 1, 1, seq] with different valid lengths per batch element)
        let mut mask_vec = vec![0.0_f32; b * seq];
        for j in 15..seq {
            mask_vec[j] = -1e9_f32;
        }
        for j in 9..seq {
            mask_vec[seq + j] = -1e9_f32;
        }
        let pad_mask = Tensor::from_vec(mask_vec, (b, 1, 1, seq), &dev)?;
        let ref_masked = naive_sdpa_mqa_ref(&q, &k, &v, Some(&pad_mask), scale)?;
        let tiled_masked = tiled_sdpa_mqa(&q, &k, &v, Some(&pad_mask), scale, 5, 8)?;
        let masked_diff = (&ref_masked - &tiled_masked)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(masked_diff < 1e-5, "masked MQA max_diff={masked_diff} >= 1e-5");
        Ok(())
    }

    #[test]
    fn eg2_rms_norm_unit_offset_and_qk_norm_parity() -> Result<()> {
        let dev = Device::Cpu;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let w_q = Tensor::from_vec((0..512).map(|i| (i as f32) * 0.001).collect::<Vec<_>>(), 512, &dev)?;
        let w_k = Tensor::from_vec(vec![0.25f32; 512], 512, &dev)?;
        tensors.insert("q_norm.weight".into(), w_q.clone());
        tensors.insert("k_norm.weight".into(), w_k.clone());
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);

        let qk_direct = Eg2QkNorm::load(512, 1e-6, false, vb.clone())?;
        let qk_offset = Eg2QkNorm::load(512, 1e-6, true, vb)?;

        let q = Tensor::randn(0.0f32, 1.0, (2, 4, 5, 512), &dev)?;
        let k = Tensor::randn(0.0f32, 1.0, (2, 1, 5, 512), &dev)?;
        let (qn, kn) = qk_direct.forward(&q, &k)?;
        assert_eq!(qn.dims4()?, (2, 4, 5, 512));
        assert_eq!(kn.dims4()?, (2, 1, 5, 512));

        let ref_q = ops::rms_norm(&q, &w_q, 1e-6)?;
        let diff_direct = (&qn - &ref_q)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_direct < 1e-5, "direct rms_norm diff={diff_direct}");

        let (qn_off, _kn_off) = qk_offset.forward(&q, &k)?;
        let ref_q_off = ops::rms_norm(&q, &(w_q + 1.0_f64)?, 1e-6)?;
        let diff_off = (&qn_off - &ref_q_off)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_off < 1e-5, "unit_offset rms_norm diff={diff_off}");
        Ok(())
    }

    #[test]
    fn ple_projection_layer_block_and_norm_quad_contracts() -> Result<()> {
        let dev = Device::Cpu;
        let h = 16usize;
        let layers = 4usize;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        tensors.insert(
            "ple.per_layer_model_projection.weight".into(),
            Tensor::randn(0.0f32, 0.05, (layers * h, h), &dev)?,
        );
        tensors.insert("ple.per_layer_projection_norm.weight".into(), Tensor::ones(h, DType::F32, &dev)?);

        for name in [
            "layer0.input_layernorm.weight",
            "layer0.post_attention_layernorm.weight",
            "layer0.pre_feedforward_layernorm.weight",
            "layer0.post_feedforward_layernorm.weight",
            "layer0.ple_block.post_per_layer_input_norm.weight",
        ] {
            tensors.insert(name.into(), Tensor::ones(h, DType::F32, &dev)?);
        }
        tensors.insert("layer0.layer_scalar".into(), Tensor::from_vec(vec![0.5f32], 1, &dev)?);
        tensors.insert(
            "layer0.ple_block.per_layer_input_gate.weight".into(),
            Tensor::randn(0.0f32, 0.05, (h, h), &dev)?,
        );
        tensors.insert(
            "layer0.ple_block.per_layer_projection.weight".into(),
            Tensor::randn(0.0f32, 0.05, (h, h), &dev)?,
        );

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let ple_proj = PleModelProjection::load(h, layers, h, 1e-6, false, vb.pp("ple"))?;
        let norm_quad = Eg2LayerNormQuad::load(h, 1e-6, false, vb.pp("layer0"))?;
        let ple_blk = PleLayerBlock::load(h, h, 1e-6, false, vb.pp("layer0.ple_block"))?;

        let x = Tensor::randn(0.0f32, 1.0, (2, 7, h), &dev)?;
        let all_ple = ple_proj.forward(&x)?;
        assert_eq!(all_ple.dims4()?, (2, 7, layers, h));

        let layer0_ple = PleModelProjection::slice_layer(&all_ple, 0)?;
        assert_eq!(layer0_ple.dims3()?, (2, 7, h));

        let x_norm = norm_quad.input_layernorm.forward(&x)?;
        let out_ple = ple_blk.forward(&x_norm, &layer0_ple)?;
        let scaled = norm_quad.scale_output(&out_ple)?;
        assert_eq!(scaled.dims3()?, (2, 7, h));
        Ok(())
    }
}
