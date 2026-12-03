//! Full Candle implementation of the `HerbEmbeddingGemma2` (`google/embeddinggemma-2`) text backbone (`HER-16` M1/M2).
//!
//! Architecture contract (verified 1:1 against `transformers==5.24.1` `EmbeddingGemma2TextModel` and
//! `full_unified/checkpoint/backbone/model.safetensors`):
//! - Scaled token embeddings (`embed_tokens` multiplied by `sqrt(hidden_size)` matching weight dtype).
//! - Projection-only PLE (`language_model.ple.*` -> `[B, L, num_layers, per_layer_dim]`, no separate `embed_tokens_per_layer` table).
//! - Heterogeneous `24`-layer bidirectional transformer trunk (`5:1` ratio):
//!   - 20 sliding layers (`abs(q_idx - kv_idx) <= 512`, `num_heads=4`, `num_kv_heads=2`, `head_dim=256`, `rope_theta=10_000.0`).
//!   - 4 full-attention layers (`05, 11, 17, 23`: `num_heads=4`, `num_kv_heads=1` MQA, `head_dim=512`, `rope_theta=1_000_000.0`)
//!     using online-softmax `tiled_sdpa_bidirectional` (`O(q_block * kv_block)` scratch vs `16 GiB` naive scores at `32K`).
//! - Per-head `q_norm` & `k_norm` (`unit_offset=false`) PLUS parameterless `v_norm` (`with_scale=false`) and attention `scaling=1.0`.
//! - 4-RMSNorm transformer block + `gelu_pytorch_tanh` gated MLP + `PleLayerBlock` + `layer_scalar`.
//! - **R6 contract:** exposes pre-projection `hidden_size` (`512`) hidden states per requested layer
//!   (for `HybridSetAttentionHead` stride-2 scalar mix and `SpatialBoxHeadV3`) separately from
//!   `language_model.norm` + `embedding_projection` (`[B, L, 768]`) and `pool_embedding_768` (`[B, 768]`).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{embedding, linear_no_bias, rotary_emb, Embedding, Linear, Module, VarBuilder};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::RwLock;

use crate::config::Eg2TextConfig;
use crate::model::nn_ops::l2_normalize_last_dim;

const DEFAULT_SDPA_Q_BLOCK: usize = 256;
const DEFAULT_SDPA_KV_BLOCK: usize = 512;

fn rms_norm_unit_var(x: &Tensor, eps: f64) -> Result<(Tensor, DType)> {
    let orig_dtype = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let mean_sq = (x32.sqr()?.mean_keepdim(D::Minus1)? + eps)?;
    let inv_rms = mean_sq.powf(-0.5)?;
    Ok((x32.broadcast_mul(&inv_rms)?, orig_dtype))
}

/// Parameterless RMSNorm (`EmbeddingGemma2RMSNorm(..., with_scale=False)`), used on `self_attn` V heads.
pub fn rms_norm_unscaled(x: &Tensor, eps: f64) -> Result<Tensor> {
    let (normed, orig_dtype) = rms_norm_unit_var(x, eps)?;
    Ok(normed.to_dtype(orig_dtype)?)
}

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
        let (normed, orig_dtype) = rms_norm_unit_var(x, self.eps)?;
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
        let input_layernorm =
            Eg2RmsNorm::load(hidden_size, eps, unit_offset, vb.pp("input_layernorm"))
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
            .or_else(|_| vb.get((), "layer_scalar").and_then(|t| t.reshape(1)))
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

/// Shared projection-only Per-Layer Embedding (`language_model.ple.*`):
/// maps `inputs_embeds` `[B, L, H]` -> `[B, L, num_layers, per_layer_dim]`.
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
        let norm = Eg2RmsNorm::load(
            per_layer_dim,
            eps,
            unit_offset,
            vb.pp("per_layer_projection_norm"),
        )
        .context("loading language_model.ple.per_layer_projection_norm")?;
        Ok(Self {
            proj,
            norm,
            num_layers,
            per_layer_dim,
            input_scale: (hidden_size as f64).powf(-0.5),
        })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let (b, l, _h) = hidden_states
            .dims3()
            .context("PleModelProjection expects 3D [B, L, H]")?;
        let projected = (self.proj.forward(hidden_states)? * self.input_scale)?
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
        let post_per_layer_input_norm = Eg2RmsNorm::load(
            hidden_size,
            eps,
            unit_offset,
            vb.pp("post_per_layer_input_norm"),
        )
        .context("loading ple_block.post_per_layer_input_norm")?;
        Ok(Self {
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
        })
    }

    pub fn forward(&self, hidden_states: &Tensor, per_layer_input: &Tensor) -> Result<Tensor> {
        let gate = self.per_layer_input_gate.forward(hidden_states)?.gelu()?;
        let gated = gate.mul(per_layer_input)?;
        let proj = self.per_layer_projection.forward(&gated)?;
        let normed = self.post_per_layer_input_norm.forward(&proj)?;
        Ok((hidden_states + normed)?)
    }
}

/// GeLU-tanh gated MLP (`language_model.layers.{i}.mlp.*`).
#[derive(Debug, Clone)]
pub struct Eg2Mlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl Eg2Mlp {
    pub fn load(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden_size, intermediate_size, vb.pp("gate_proj"))
                .context("loading mlp.gate_proj")?,
            up_proj: linear_no_bias(hidden_size, intermediate_size, vb.pp("up_proj"))
                .context("loading mlp.up_proj")?,
            down_proj: linear_no_bias(intermediate_size, hidden_size, vb.pp("down_proj"))
                .context("loading mlp.down_proj")?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.gelu()?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(gate * up)?)?)
    }
}

fn expand_kv_block_for_mqa(
    kv_blk: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
) -> Result<Tensor> {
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

fn build_bidirectional_window_tile_mask(
    qs: usize,
    q_len: usize,
    ks: usize,
    k_len: usize,
    window: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    if q_len == 0 || k_len == 0 {
        return Ok(None);
    }
    let qe_last = qs + q_len - 1;
    let ke_last = ks + k_len - 1;
    let max_dist = qs.abs_diff(ke_last).max(qe_last.abs_diff(ks));
    if max_dist <= window {
        return Ok(None);
    }
    let q_idx = Tensor::arange(qs as f32, (qs + q_len) as f32, device)?.reshape((1, 1, q_len, 1))?;
    let k_idx = Tensor::arange(ks as f32, (ks + k_len) as f32, device)?.reshape((1, 1, 1, k_len))?;
    let valid = q_idx
        .broadcast_sub(&k_idx)?
        .abs()?
        .le(window as f32)?
        .to_dtype(DType::F32)?;
    Ok(Some(valid.affine(1e9_f64, -1e9_f64)?))
}

/// Online-softmax tiled bidirectional SDPA computed in FP32 accumulation over `O(q_block * kv_block)` scratch.
///
/// Handles both:
/// - Full bidirectional MQA attention (`sliding_window = None`, e.g., EG2 layers `05, 11, 17, 23` with `head_dim=512`), and
/// - Symmetric bidirectional sliding-window GQA attention (`sliding_window = Some(w)` enforcing `abs(q - k) <= w`),
/// skipping all key blocks strictly outside `[qs - w, qe + w)` so memory stays bounded through `32K` tokens.
pub fn tiled_sdpa_bidirectional(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
    sliding_window: Option<usize>,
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
    let apply_scale = (scale - 1.0).abs() > 1e-12;
    let mut q_outputs: Vec<Tensor> = Vec::with_capacity(lq.div_ceil(qb));

    for qs in (0..lq).step_by(qb) {
        let q_len = (lq - qs).min(qb);
        let qe = qs + q_len;
        let q_blk = q.narrow(2, qs, q_len)?.to_dtype(DType::F32)?.contiguous()?;

        let (k_min, k_max) = match sliding_window {
            Some(w) => (qs.saturating_sub(w), (qe + w).min(lk)),
            None => (0, lk),
        };
        if k_min >= k_max {
            q_outputs.push(Tensor::zeros((b, num_heads, q_len, head_dim), orig_dtype, q.device())?);
            continue;
        }

        let mut m_state: Option<Tensor> = None;
        let mut l_state: Option<Tensor> = None;
        let mut acc_state: Option<Tensor> = None;

        for ks in (k_min..k_max).step_by(kb) {
            let k_len = (k_max - ks).min(kb);
            let k_raw = k.narrow(2, ks, k_len)?.to_dtype(DType::F32)?;
            let v_raw = v.narrow(2, ks, k_len)?.to_dtype(DType::F32)?;
            let k_blk_t = expand_kv_block_for_mqa(&k_raw, num_heads, num_kv_heads)?
                .transpose(2, 3)?
                .contiguous()?;
            let v_blk = expand_kv_block_for_mqa(&v_raw, num_heads, num_kv_heads)?;

            let mut scores = q_blk.matmul(&k_blk_t)?;
            if apply_scale {
                scores = (scores * scale)?;
            }
            if let Some(w) = sliding_window {
                if let Some(band) =
                    build_bidirectional_window_tile_mask(qs, q_len, ks, k_len, w, q.device())?
                {
                    scores = scores.broadcast_add(&band)?;
                }
            }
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
                    let acc_new =
                        (acc_prev.broadcast_mul(&exp_prev)? + exp_scores.matmul(&v_blk)?)?;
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

/// Online-softmax tiled SDPA computed in FP32 accumulation over `O(q_block * kv_block)` scratch.
///
/// Backward-compatible M1 entrypoint delegating to [`tiled_sdpa_bidirectional`] with `sliding_window = None`.
pub fn tiled_sdpa_mqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
    scale: f64,
    q_block: usize,
    kv_block: usize,
) -> Result<Tensor> {
    tiled_sdpa_bidirectional(q, k, v, additive_mask, None, scale, q_block, kv_block)
}

/// Convert `[B, L]` key attention mask (`>0` valid, `0` padded) to `[B, 1, 1, L]` FP32 additive mask (`None` if unpadded).
pub fn attention_mask_2d_to_additive(mask_2d: &Tensor) -> Result<Option<Tensor>> {
    let (b, l) = mask_2d
        .dims2()
        .context("EG2 attention_mask must be 2D [B, L]")?;
    let valid_f32 = mask_2d
        .to_dtype(DType::F32)?
        .gt(0.0f64)?
        .to_dtype(DType::F32)?;
    let min_val = valid_f32.min_all()?.to_scalar::<f32>()?;
    if min_val > 0.5 {
        return Ok(None);
    }
    Ok(Some(valid_f32.affine(1e9_f64, -1e9_f64)?.reshape((b, 1, 1, l))?))
}

/// Bidirectional EG2 self-attention block with per-layer Q/K/V RMSNorm (`v_norm` unscaled), RoPE, and `scaling=1.0`.
#[derive(Debug, Clone)]
pub struct Eg2TextAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub qk_norm: Eg2QkNorm,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
}

impl Eg2TextAttention {
    pub fn load(cfg: &Eg2TextConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let spec = cfg.layer_attention_spec(layer_idx);
        let h = cfg.hidden_size;
        let q_out = spec.num_attention_heads * spec.head_dim;
        let kv_out = spec.num_key_value_heads * spec.head_dim;
        Ok(Self {
            q_proj: linear_no_bias(h, q_out, vb.pp("q_proj"))
                .with_context(|| format!("layer {layer_idx} q_proj"))?,
            k_proj: linear_no_bias(h, kv_out, vb.pp("k_proj"))
                .with_context(|| format!("layer {layer_idx} k_proj"))?,
            v_proj: linear_no_bias(h, kv_out, vb.pp("v_proj"))
                .with_context(|| format!("layer {layer_idx} v_proj"))?,
            o_proj: linear_no_bias(q_out, h, vb.pp("o_proj"))
                .with_context(|| format!("layer {layer_idx} o_proj"))?,
            qk_norm: Eg2QkNorm::load(spec.head_dim, cfg.rms_norm_eps, false, vb)
                .with_context(|| format!("layer {layer_idx} qk_norm"))?,
            num_heads: spec.num_attention_heads,
            num_kv_heads: spec.num_key_value_heads,
            head_dim: spec.head_dim,
            sliding_window: spec.sliding_window,
            rope_theta: spec.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, l, _h) = hidden_states.dims3()?;
        let q = self
            .q_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.qk_norm.q_norm.forward(&q)?.contiguous()?;
        let k = self.qk_norm.k_norm.forward(&k)?.contiguous()?;
        let v = rms_norm_unscaled(&v, self.rms_norm_eps)?.contiguous()?;

        let q = rotary_emb::rope(&q, cos, sin)?;
        let k = rotary_emb::rope(&k, cos, sin)?;

        // Because q_norm and k_norm normalize Q/K to unit RMS, EmbeddingGemma2Attention sets scaling=1.0.
        let attn = tiled_sdpa_bidirectional(
            &q,
            &k,
            &v,
            pad_mask,
            self.sliding_window,
            1.0,
            DEFAULT_SDPA_Q_BLOCK,
            DEFAULT_SDPA_KV_BLOCK,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        Ok(self.o_proj.forward(&attn)?)
    }
}

/// Complete single bidirectional `EmbeddingGemma2EncoderLayer` block.
#[derive(Debug, Clone)]
pub struct Eg2EncoderLayer {
    pub self_attn: Eg2TextAttention,
    pub mlp: Eg2Mlp,
    pub norms: Eg2LayerNormQuad,
    pub ple_block: PleLayerBlock,
}

impl Eg2EncoderLayer {
    pub fn load(cfg: &Eg2TextConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: Eg2TextAttention::load(cfg, layer_idx, vb.pp("self_attn"))?,
            mlp: Eg2Mlp::load(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))
                .with_context(|| format!("layer {layer_idx} mlp"))?,
            norms: Eg2LayerNormQuad::load(cfg.hidden_size, cfg.rms_norm_eps, false, vb.clone())
                .with_context(|| format!("layer {layer_idx} norms"))?,
            ple_block: PleLayerBlock::load(
                cfg.hidden_size,
                cfg.hidden_size_per_layer_input,
                cfg.rms_norm_eps,
                false,
                vb.pp("ple_block"),
            )
            .with_context(|| format!("layer {layer_idx} ple_block"))?,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        per_layer_input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = hidden_states;
        let normed_in = self.norms.input_layernorm.forward(hidden_states)?;
        let attn = self.self_attn.forward(&normed_in, cos, sin, pad_mask)?;
        let post_attn = self.norms.post_attention_layernorm.forward(&attn)?;
        let h = (residual + post_attn)?;

        let residual = &h;
        let pre_ff = self.norms.pre_feedforward_layernorm.forward(&h)?;
        let mlp_out = self.mlp.forward(&pre_ff)?;
        let post_ff = self.norms.post_feedforward_layernorm.forward(&mlp_out)?;
        let h = (residual + post_ff)?;

        let h = self.ple_block.forward(&h, per_layer_input)?;
        self.norms.scale_output(&h)
    }
}

fn build_rope_tables(
    head_dim: usize,
    theta: f64,
    seq_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0_f64 / theta.powf(((2 * i) as f32 / (head_dim as f32)) as f64)) as f32)
        .collect();
    let mut cos_vec = Vec::with_capacity(seq_len * half);
    let mut sin_vec = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        let p = pos as f32;
        for &inv in &inv_freq {
            let angle = p * inv;
            cos_vec.push(angle.cos());
            sin_vec.push(angle.sin());
        }
    }
    let cos = Tensor::from_vec(cos_vec, (seq_len, half), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_vec, (seq_len, half), device)?.to_dtype(dtype)?;
    Ok((cos.contiguous()?, sin.contiguous()?))
}

/// Output bundle returned by [`Eg2TextModel::forward`] / [`Eg2TextModel::forward_with_taps`].
#[derive(Debug, Clone)]
pub struct Eg2TextOutput {
    /// Pre-projection `hidden_size` (`512`) states `(layer_idx, [B, L, H])` captured directly at
    /// requested encoder layer outputs BEFORE `language_model.norm` and `embedding_projection` (R6).
    pub tapped_layers: Vec<(usize, Tensor)>,
    /// Final transformer block output `[B, L, hidden_size]` (`512`, pre-norm & pre-projection).
    pub last_layer_hidden_states: Tensor,
    /// Post-`norm` + `embedding_projection` token embeddings `[B, L, embedding_dim]` (`768`).
    pub embedding_hs: Tensor,
    /// L2-normalized FP32 mean-pooled `[B, embedding_dim]` (`768`) sequence embedding.
    pub pooled_embedding: Tensor,
}

/// Resolve `language_model` prefix automatically whether caller passes trunk or multimodal `VarBuilder`.
fn resolve_eg2_root(base: VarBuilder<'_>) -> VarBuilder<'_> {
    if base.contains_tensor("embed_tokens.weight") {
        base
    } else if base.contains_tensor("language_model.embed_tokens.weight") {
        base.pp("language_model")
    } else {
        base
    }
}

/// Complete heterogeneous 24-layer `EmbeddingGemma2TextModel` backbone in Candle.
pub struct Eg2TextModel {
    pub config: Eg2TextConfig,
    pub embed_tokens: Embedding,
    pub embed_scale: f64,
    pub ple: PleModelProjection,
    pub layers: Vec<Eg2EncoderLayer>,
    pub norm: Eg2RmsNorm,
    pub embedding_projection: Linear,
    rope_cache: RwLock<HashMap<(usize, u64), (Tensor, Tensor)>>,
    pub dtype: DType,
    pub device: Device,
}

impl Eg2TextModel {
    /// Load `EmbeddingGemma2TextModel` weights from `vb` (either already scoped to `language_model`
    /// or the root multimodal `backbone/model.safetensors` `VarBuilder`).
    ///
    /// Keeps `language_model.norm` and `language_model.embedding_projection` (`~0.78 MiB`) in `F32`
    /// even when the 24-layer trunk is loaded in `BF16` (`HER-16` M2/M3 finding).
    pub fn load(cfg: &Eg2TextConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_f32_head_proj(cfg, vb, None)
    }

    /// Load from safetensors file paths, mmaps trunk in `dtype` while loading the tiny
    /// `language_model.norm` + `embedding_projection` directly in lossless `DType::F32`.
    pub fn load_from_safetensors(
        cfg: &Eg2TextConfig,
        paths: &[PathBuf],
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        // SAFETY: read-only memory mapping of local safetensors weights for inference.
        let trunk_vb = unsafe { VarBuilder::from_mmaped_safetensors(paths, dtype, device)? };
        let f32_vb = if dtype == DType::F32 {
            None
        } else {
            // SAFETY: second read-only mmap view strictly used to read F32 norm + embedding_projection.
            Some(unsafe { VarBuilder::from_mmaped_safetensors(paths, DType::F32, device)? })
        };
        Self::load_with_f32_head_proj(cfg, trunk_vb, f32_vb)
    }

    pub fn load_with_f32_head_proj(
        cfg: &Eg2TextConfig,
        vb: VarBuilder,
        f32_vb: Option<VarBuilder>,
    ) -> Result<Self> {
        let root_vb = resolve_eg2_root(vb);
        let proj_vb = f32_vb.map(resolve_eg2_root).unwrap_or_else(|| root_vb.clone());
        let dtype = root_vb.dtype();
        let device = root_vb.device().clone();

        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, root_vb.pp("embed_tokens"))
            .context("loading language_model.embed_tokens")?;
        let ple = PleModelProjection::load(
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.hidden_size_per_layer_input,
            cfg.rms_norm_eps,
            false,
            root_vb.pp("ple"),
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Eg2EncoderLayer::load(cfg, i, root_vb.pp(format!("layers.{i}")))?);
        }

        let norm_raw = Eg2RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, false, proj_vb.pp("norm"))
            .context("loading language_model.norm")?;
        let norm = if norm_raw.weight.dtype() == DType::F32 {
            norm_raw
        } else {
            Eg2RmsNorm::from_tensor(
                norm_raw.weight.to_dtype(DType::F32)?.contiguous()?,
                norm_raw.eps,
                norm_raw.unit_offset,
            )
        };
        let proj_w = proj_vb
            .pp("embedding_projection")
            .get((cfg.embedding_dim, cfg.hidden_size), "weight")
            .context("loading language_model.embedding_projection")?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let embedding_projection = Linear::new(proj_w, None);

        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            embed_scale: (cfg.hidden_size as f64).sqrt(),
            ple,
            layers,
            norm,
            embedding_projection,
            rope_cache: RwLock::new(HashMap::new()),
            dtype,
            device,
        })
    }

    /// Embed `[B, L]` token IDs and apply EG2 `sqrt(hidden_size)` scaling in `embed_tokens` dtype.
    pub fn embed_tokens_scaled(&self, input_ids: &Tensor) -> Result<Tensor> {
        let emb = self.embed_tokens.forward(input_ids)?;
        let scale = Tensor::new(self.embed_scale as f32, emb.device())?.to_dtype(emb.dtype())?;
        Ok(emb.broadcast_mul(&scale)?)
    }

    fn rope_for_spec(&self, head_dim: usize, theta: f64, seq_len: usize) -> Result<(Tensor, Tensor)> {
        let key = (head_dim, theta.to_bits());
        {
            let guard = self.rope_cache.read().unwrap();
            if let Some((c, s)) = guard.get(&key) {
                if c.dim(0)? >= seq_len {
                    return Ok((
                        c.narrow(0, 0, seq_len)?.contiguous()?,
                        s.narrow(0, 0, seq_len)?.contiguous()?,
                    ));
                }
            }
        }
        let alloc_len = seq_len.max(512);
        let tables = build_rope_tables(head_dim, theta, alloc_len, self.dtype, &self.device)?;
        let mut guard = self.rope_cache.write().unwrap();
        let entry = guard.entry(key).or_insert(tables);
        if entry.0.dim(0)? < seq_len {
            *entry = build_rope_tables(head_dim, theta, seq_len, self.dtype, &self.device)?;
        }
        Ok((
            entry.0.narrow(0, 0, seq_len)?.contiguous()?,
            entry.1.narrow(0, 0, seq_len)?.contiguous()?,
        ))
    }

    /// Forward pass returning every pre-projection layer output (`0..num_hidden_layers`) plus final `768`-d embeddings.
    pub fn forward(&self, input_ids: &Tensor, attention_mask: Option<&Tensor>) -> Result<Eg2TextOutput> {
        self.forward_with_taps(input_ids, attention_mask, None)
    }

    /// Forward pass returning pre-projection `hidden_size` taps for `tap_indices` (`None` = all layers).
    pub fn forward_with_taps(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        tap_indices: Option<&[usize]>,
    ) -> Result<Eg2TextOutput> {
        let inputs_embeds = self.embed_tokens_scaled(input_ids)?;
        self.forward_embeds_with_taps(&inputs_embeds, attention_mask, tap_indices)
    }

    /// Forward pass from pre-embedded `[B, L, hidden_size]` tokens (supporting M3 multimodal scatter).
    pub fn forward_embeds_with_taps(
        &self,
        inputs_embeds: &Tensor,
        attention_mask: Option<&Tensor>,
        tap_indices: Option<&[usize]>,
    ) -> Result<Eg2TextOutput> {
        let (b, seq_len, h) = inputs_embeds
            .dims3()
            .context("Eg2TextModel expects [B, L, H] inputs_embeds")?;
        if h != self.config.hidden_size {
            bail!(
                "Eg2TextModel hidden_size mismatch: got {h}, expected {}",
                self.config.hidden_size
            );
        }
        if seq_len > self.config.max_position_embeddings {
            bail!(
                "Sequence length {seq_len} exceeds EG2 max_position_embeddings {}",
                self.config.max_position_embeddings
            );
        }

        let requested: Vec<usize> = match tap_indices {
            Some(idxs) => {
                for &idx in idxs {
                    if idx >= self.layers.len() {
                        bail!("Requested layer tap {idx} >= num_hidden_layers {}", self.layers.len());
                    }
                }
                idxs.to_vec()
            }
            None => (0..self.layers.len()).collect(),
        };
        let wanted_set: HashSet<usize> = requested.iter().copied().collect();

        let pad_mask = match attention_mask {
            Some(m) => {
                let (mb, ml) = m.dims2().context("EG2 attention_mask must be [B, L]")?;
                if mb != b || ml != seq_len {
                    bail!("attention_mask shape ({mb}, {ml}) != inputs ({b}, {seq_len})");
                }
                attention_mask_2d_to_additive(m)?
            }
            None => None,
        };

        let per_layer_inputs = self.ple.forward(inputs_embeds)?;
        let mut rope_by_spec: HashMap<(usize, u64), (Tensor, Tensor)> = HashMap::new();
        for layer in &self.layers {
            let spec_key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
            if let std::collections::hash_map::Entry::Vacant(e) = rope_by_spec.entry(spec_key) {
                e.insert(self.rope_for_spec(
                    layer.self_attn.head_dim,
                    layer.self_attn.rope_theta,
                    seq_len,
                )?);
            }
        }

        let mut hidden_states = inputs_embeds.clone();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(wanted_set.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let ple_i = PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
            let spec_key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
            let (cos, sin) = rope_by_spec
                .get(&spec_key)
                .expect("precomputed RoPE table for layer");
            hidden_states = layer.forward(&hidden_states, &ple_i, cos, sin, pad_mask.as_ref())?;
            if wanted_set.contains(&idx) {
                captured.insert(idx, hidden_states.clone());
            }
        }

        let mut tapped_layers = Vec::with_capacity(requested.len());
        for idx in requested {
            if let Some(t) = captured.get(&idx) {
                tapped_layers.push((idx, t.clone()));
            }
        }

        let last_layer_hidden_states = hidden_states;
        let last_f32 = if last_layer_hidden_states.dtype() == DType::F32 {
            last_layer_hidden_states.clone()
        } else {
            last_layer_hidden_states.to_dtype(DType::F32)?
        };
        let post_norm = self.norm.forward(&last_f32)?;
        let embedding_hs = self.embedding_projection.forward(&post_norm)?;
        let pooled_embedding = Self::pool_embedding_768(&embedding_hs, attention_mask)?;

        Ok(Eg2TextOutput {
            tapped_layers,
            last_layer_hidden_states,
            embedding_hs,
            pooled_embedding,
        })
    }

    /// L2-normalized FP32 mean pool matching `herb_embeddinggemma2.py:pool_embedding_768`.
    pub fn pool_embedding_768(
        embedding_hs: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let hs32 = embedding_hs.to_dtype(DType::F32)?;
        let pooled = match attention_mask {
            None => hs32.mean(1)?,
            Some(mask) => {
                let m32 = mask
                    .to_dtype(DType::F32)?
                    .gt(0.0f64)?
                    .to_dtype(DType::F32)?
                    .unsqueeze(D::Minus1)?;
                let denom = m32.sum(1)?.clamp(1.0, f64::INFINITY)?;
                hs32.broadcast_mul(&m32)?.sum(1)?.broadcast_div(&denom)?
            }
        };
        Ok(l2_normalize_last_dim(&pooled, 1e-6)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Eg2PerLayerConfig, Eg2RopeParameters, Eg2RopeSpec, JointHeadConfig};
    use candle_core::{Device, Tensor};
    use candle_nn::{ops, VarBuilder};
    use std::collections::HashMap;

    fn naive_sdpa_mqa_ref(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        additive_mask: Option<&Tensor>,
        sliding_window: Option<usize>,
        scale: f64,
    ) -> Result<Tensor> {
        let (_b, num_heads, lq, _d) = q.dims4()?;
        let (_bk, num_kv_heads, lk, _dk) = k.dims4()?;
        let k_exp = expand_kv_block_for_mqa(&k.to_dtype(DType::F32)?, num_heads, num_kv_heads)?;
        let v_exp = expand_kv_block_for_mqa(&v.to_dtype(DType::F32)?, num_heads, num_kv_heads)?;
        let mut scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k_exp.transpose(2, 3)?.contiguous()?)?
            * scale)?;
        if let Some(w) = sliding_window {
            if let Some(band) = build_bidirectional_window_tile_mask(0, lq, 0, lk, w, q.device())? {
                scores = scores.broadcast_add(&band)?;
            }
        }
        if let Some(m) = additive_mask {
            scores = scores.broadcast_add(&m.to_dtype(DType::F32)?)?;
        }
        let probs = ops::softmax_last_dim(&scores)?;
        Ok(probs.matmul(&v_exp)?)
    }

    fn tiny_eg2_text_config(num_layers: usize, sliding_window: usize) -> Eg2TextConfig {
        let layer_types: Vec<String> = (0..num_layers)
            .map(|i| {
                if i % 6 == 5 {
                    "full_attention".to_string()
                } else {
                    "sliding_attention".to_string()
                }
            })
            .collect();
        let mut per_layer_config = HashMap::new();
        for (i, lt) in layer_types.iter().enumerate() {
            if lt == "full_attention" {
                per_layer_config.insert(
                    format!("{i:02}"),
                    Eg2PerLayerConfig {
                        head_dim: Some(32),
                        num_key_value_heads: Some(1),
                    },
                );
            }
        }
        Eg2TextConfig {
            vocab_size: 128,
            hidden_size: 32,
            embedding_dim: 48,
            intermediate_size: 64,
            num_hidden_layers: num_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            hidden_size_per_layer_input: 24,
            layer_types,
            per_layer_config,
            sliding_window,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            rope_parameters: Eg2RopeParameters {
                full_attention: Some(Eg2RopeSpec {
                    rope_theta: 1_000_000.0,
                    rope_type: Some("default".into()),
                }),
                sliding_attention: Some(Eg2RopeSpec {
                    rope_theta: 10_000.0,
                    rope_type: Some("default".into()),
                }),
            },
            bos_token_id: Some(2),
            eos_token_id: Some(1),
            pad_token_id: Some(0),
        }
    }

    fn build_synthetic_eg2_tensors(cfg: &Eg2TextConfig, dev: &Device) -> Result<HashMap<String, Tensor>> {
        let mut tensors = HashMap::new();
        let h = cfg.hidden_size;
        let ple_dim = cfg.hidden_size_per_layer_input;

        tensors.insert(
            "language_model.embed_tokens.weight".into(),
            Tensor::randn(0.0f32, 0.05, (cfg.vocab_size, h), dev)?,
        );
        tensors.insert(
            "language_model.ple.per_layer_model_projection.weight".into(),
            Tensor::randn(0.0f32, 0.05, (cfg.num_hidden_layers * ple_dim, h), dev)?,
        );
        tensors.insert(
            "language_model.ple.per_layer_projection_norm.weight".into(),
            Tensor::ones(ple_dim, DType::F32, dev)?,
        );
        tensors.insert(
            "language_model.norm.weight".into(),
            Tensor::ones(h, DType::F32, dev)?,
        );
        tensors.insert(
            "language_model.embedding_projection.weight".into(),
            Tensor::randn(0.0f32, 0.05, (cfg.embedding_dim, h), dev)?,
        );

        for i in 0..cfg.num_hidden_layers {
            let p = format!("language_model.layers.{i}");
            let spec = cfg.layer_attention_spec(i);
            let q_out = spec.num_attention_heads * spec.head_dim;
            let kv_out = spec.num_key_value_heads * spec.head_dim;

            for norm_name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "ple_block.post_per_layer_input_norm.weight",
            ] {
                tensors.insert(format!("{p}.{norm_name}"), Tensor::ones(h, DType::F32, dev)?);
            }
            tensors.insert(
                format!("{p}.layer_scalar"),
                Tensor::from_vec(vec![0.9f32], 1, dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                Tensor::ones(spec.head_dim, DType::F32, dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                Tensor::ones(spec.head_dim, DType::F32, dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (q_out, h), dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (kv_out, h), dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (kv_out, h), dev)?,
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (h, q_out), dev)?,
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (cfg.intermediate_size, h), dev)?,
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (cfg.intermediate_size, h), dev)?,
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                Tensor::randn(0.0f32, 0.05, (h, cfg.intermediate_size), dev)?,
            );
            tensors.insert(
                format!("{p}.ple_block.per_layer_input_gate.weight"),
                Tensor::randn(0.0f32, 0.05, (ple_dim, h), dev)?,
            );
            tensors.insert(
                format!("{p}.ple_block.per_layer_projection.weight"),
                Tensor::randn(0.0f32, 0.05, (h, ple_dim), dev)?,
            );
        }
        Ok(tensors)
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

        let ref_unmasked = naive_sdpa_mqa_ref(&q, &k, &v, None, None, scale)?;
        let tiled_unmasked = tiled_sdpa_mqa(&q, &k, &v, None, scale, 6, 7)?;
        let max_diff = (&ref_unmasked - &tiled_unmasked)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff < 1e-5, "unmasked MQA max_diff={max_diff} >= 1e-5");

        let mut mask_vec = vec![0.0_f32; b * seq];
        for j in 15..seq {
            mask_vec[j] = -1e9_f32;
        }
        for j in 9..seq {
            mask_vec[seq + j] = -1e9_f32;
        }
        let pad_mask = Tensor::from_vec(mask_vec, (b, 1, 1, seq), &dev)?;
        let ref_masked = naive_sdpa_mqa_ref(&q, &k, &v, Some(&pad_mask), None, scale)?;
        let tiled_masked = tiled_sdpa_mqa(&q, &k, &v, Some(&pad_mask), scale, 5, 8)?;
        let masked_diff = (&ref_masked - &tiled_masked)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(masked_diff < 1e-5, "masked MQA max_diff={masked_diff} >= 1e-5");
        Ok(())
    }

    #[test]
    fn tiled_sdpa_bidirectional_sliding_window_matches_dense_and_boundary() -> Result<()> {
        let dev = Device::Cpu;
        let b = 2usize;
        let h = 4usize;
        let h_kv = 2usize;
        let seq = 19usize;
        let hd = 64usize;
        let window = 4usize;

        let q = Tensor::randn(0.0f32, 0.5, (b, h, seq, hd), &dev)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h_kv, seq, hd), &dev)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h_kv, seq, hd), &dev)?;
        let pad = Tensor::from_vec(
            {
                let mut m = vec![1_u32; b * seq];
                for j in 14..seq {
                    m[seq + j] = 0;
                }
                m
            },
            (b, seq),
            &dev,
        )?;
        let add_pad = attention_mask_2d_to_additive(&pad)?;

        let ref_sw_unpadded = naive_sdpa_mqa_ref(&q, &k, &v, None, Some(window), 1.0)?;
        // Non-divisible tile sizes (q_block=5, kv_block=3) exercise interior, edge, and skipped tiles.
        let tiled_sw_unpadded =
            tiled_sdpa_bidirectional(&q, &k, &v, None, Some(window), 1.0, 5, 3)?;
        let unpadded_diff = (&ref_sw_unpadded - &tiled_sw_unpadded)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            unpadded_diff < 1e-5,
            "unpadded sliding window diff={unpadded_diff} >= 1e-5"
        );

        let ref_sw = naive_sdpa_mqa_ref(&q, &k, &v, add_pad.as_ref(), Some(window), 1.0)?;
        let tiled_sw = tiled_sdpa_bidirectional(
            &q,
            &k,
            &v,
            add_pad.as_ref(),
            Some(window),
            1.0,
            5,
            3,
        )?;
        // Restrict diff check to valid (non-padded) query tokens, since fully-masked query positions
        // (window 100% padded) have no valid keys in either implementation.
        let valid_q = pad.to_dtype(DType::F32)?.reshape((b, 1, seq, 1))?;
        let diff = ((&ref_sw - &tiled_sw)?.broadcast_mul(&valid_q)?)
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5, "padded sliding window valid-token diff={diff} >= 1e-5");

        // Verify inclusive |q - k| <= window boundary directly: perturbing k[window] affects q=0,
        // while perturbing k[window + 1] has strictly zero effect on q=0.
        let out_base = tiled_sdpa_bidirectional(&q, &k, &v, None, Some(window), 1.0, 5, 3)?;
        let mut k_far_vec = k.flatten_all()?.to_vec1::<f32>()?;
        // Perturb key index (window + 1) across heads/batch:
        let target_k = window + 1;
        for bi in 0..b {
            for hi in 0..h_kv {
                let offset = ((bi * h_kv + hi) * seq + target_k) * hd;
                for d in 0..hd {
                    k_far_vec[offset + d] += 50.0;
                }
            }
        }
        let k_far = Tensor::from_vec(k_far_vec, (b, h_kv, seq, hd), &dev)?;
        let out_far = tiled_sdpa_bidirectional(&q, &k_far, &v, None, Some(window), 1.0, 5, 3)?;
        let q0_far_diff = (&out_base.narrow(2, 0, 1)? - &out_far.narrow(2, 0, 1)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            q0_far_diff < 1e-6,
            "key beyond sliding_window={window} leaked to q=0 (diff={q0_far_diff})"
        );
        Ok(())
    }

    #[test]
    fn eg2_rms_norm_unit_offset_and_qk_norm_parity() -> Result<()> {
        let dev = Device::Cpu;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let w_q = Tensor::from_vec(
            (0..512).map(|i| (i as f32) * 0.001).collect::<Vec<_>>(),
            512,
            &dev,
        )?;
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

        // Parameterless v_norm matches rms_norm(..., ones, eps)
        let vn = rms_norm_unscaled(&k, 1e-6)?;
        let ones = Tensor::ones(512, DType::F32, &dev)?;
        let ref_v = ops::rms_norm(&k, &ones, 1e-6)?;
        let diff_v = (&vn - &ref_v)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_v < 1e-5, "unscaled v_norm diff={diff_v}");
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
        tensors.insert(
            "ple.per_layer_projection_norm.weight".into(),
            Tensor::ones(h, DType::F32, &dev)?,
        );

        for name in [
            "layer0.input_layernorm.weight",
            "layer0.post_attention_layernorm.weight",
            "layer0.pre_feedforward_layernorm.weight",
            "layer0.post_feedforward_layernorm.weight",
            "layer0.ple_block.post_per_layer_input_norm.weight",
        ] {
            tensors.insert(name.into(), Tensor::ones(h, DType::F32, &dev)?);
        }
        tensors.insert(
            "layer0.layer_scalar".into(),
            Tensor::from_vec(vec![0.5f32], 1, &dev)?,
        );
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

    #[test]
    fn full_eg2_text_model_synthetic_forward_r6_taps_and_sliding_isolation() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_eg2_text_config(6, 3);
        let tensors = build_synthetic_eg2_tensors(&cfg, &dev)?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let model = Eg2TextModel::load(&cfg, vb)?;

        assert_eq!(model.layers.len(), 6);
        assert_eq!(model.layers[0].self_attn.sliding_window, Some(3));
        assert_eq!(model.layers[0].self_attn.num_kv_heads, 2);
        assert_eq!(model.layers[0].self_attn.head_dim, 16);
        assert_eq!(model.layers[5].self_attn.sliding_window, None);
        assert_eq!(model.layers[5].self_attn.num_kv_heads, 1);
        assert_eq!(model.layers[5].self_attn.head_dim, 32);

        let jhc = JointHeadConfig {
            kind: "hybrid_sab".into(),
            hidden_size: cfg.hidden_size,
            num_layers: cfg.num_hidden_layers,
            width: 24,
            sab_heads: 4,
            sab_ffn: 48,
            scalar_mix_stride: 2,
            use_scalar_mix: true,
            per_type_scalar_mix: false,
            scalar_mix_layer_indices: None,
        };
        let taps = jhc.selected_indices(); // 1-indexed stride 2 -> [1, 3, 5]
        assert_eq!(taps, vec![1, 3, 5]);

        let ids = Tensor::from_vec(vec![2_u32, 10, 20, 30, 40, 50, 60, 70, 80], (1, 9), &dev)?;
        let out = model.forward_with_taps(&ids, None, Some(&taps))?;

        // R6 enforcement: tapped layers are pre-projection hidden_size (32), while embedding_hs is embedding_dim (48)
        assert_eq!(out.tapped_layers.len(), taps.len());
        for (expected_idx, (got_idx, t)) in taps.iter().zip(out.tapped_layers.iter()) {
            assert_eq!(got_idx, expected_idx);
            assert_eq!(t.dims3()?, (1, 9, cfg.hidden_size));
        }
        assert_eq!(out.last_layer_hidden_states.dims3()?, (1, 9, cfg.hidden_size));
        assert_eq!(out.embedding_hs.dims3()?, (1, 9, cfg.embedding_dim));
        assert_eq!(out.pooled_embedding.dims2()?, (1, cfg.embedding_dim));

        let l2 = out
            .pooled_embedding
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()?
            .sqrt();
        assert!((l2 - 1.0).abs() < 1e-5, "pooled L2 norm={l2}");

        // Padding invariance on valid prefix (1 token padded with mask=0 -> unpadded single-row matches)
        let short_ids = Tensor::from_vec(vec![2_u32, 10, 20, 30, 40, 50], (1, 6), &dev)?;
        let padded_ids = Tensor::from_vec(vec![2_u32, 10, 20, 30, 40, 50, 0, 0, 0], (1, 9), &dev)?;
        let pad_mask = Tensor::from_vec(vec![1_u32, 1, 1, 1, 1, 1, 0, 0, 0], (1, 9), &dev)?;
        let out_short = model.forward(&short_ids, None)?;
        let out_padded = model.forward(&padded_ids, Some(&pad_mask))?;
        let pad_pool_diff = (&out_short.pooled_embedding - &out_padded.pooled_embedding)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            pad_pool_diff < 1e-5,
            "trailing attention_mask=0 padding leaked into pooled embedding (diff={pad_pool_diff})"
        );

        // Sliding-window isolation: mutating token 8 (distance > window=3 from pos 0) cannot affect layer 0 at pos 0,
        // while layer 5 (full attention) reflects global token interaction.
        let ids_mut = Tensor::from_vec(vec![2_u32, 10, 20, 30, 40, 50, 60, 70, 99], (1, 9), &dev)?;
        let out_base_all = model.forward(&ids, None)?;
        let out_mut_all = model.forward(&ids_mut, None)?;
        let l0_p0_diff = (&out_base_all.tapped_layers[0].1.narrow(1, 0, 1)?
            - &out_mut_all.tapped_layers[0].1.narrow(1, 0, 1)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            l0_p0_diff < 1e-6,
            "layer 0 sliding window leaked pos 8 into pos 0 (diff={l0_p0_diff})"
        );
        let l5_p0_diff = (&out_base_all.tapped_layers[5].1.narrow(1, 0, 1)?
            - &out_mut_all.tapped_layers[5].1.narrow(1, 0, 1)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            l5_p0_diff > 1e-6,
            "layer 5 full attention failed to propagate global token change (diff={l5_p0_diff})"
        );

        // Input-embeds equivalence (required for M3 multimodal splice)
        let emb_in = model.embed_tokens_scaled(&ids)?;
        let out_from_emb = model.forward_embeds_with_taps(&emb_in, None, Some(&taps))?;
        let emb_equiv_diff = (&out.pooled_embedding - &out_from_emb.pooled_embedding)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(emb_equiv_diff < 1e-6, "forward_embeds_with_taps diverged ({emb_equiv_diff})");
        Ok(())
    }
}
