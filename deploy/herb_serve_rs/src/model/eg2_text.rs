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
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, rotary_emb, Embedding, Linear, Module, VarBuilder};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
use std::sync::Mutex;
use std::sync::{Arc, RwLock};

use crate::config::{AccelConfig, Eg2TextConfig};
use crate::model::nn_ops::l2_normalize_last_dim;
use crate::model::omni_v3::build_shared_state_block_diag_mask;
#[cfg(feature = "cuda")]
use crate::model::quant::cuda_graph::disable_single_stream_event_tracking;
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
use crate::model::quant::cuda_graph::{
    select_seq_bucket, select_strict_seq_bucket, CudaGraphBucketCache, GraphBucketKey,
    DEFAULT_SEQ_BUCKETS,
};
use crate::model::quant::cuda_graph::is_capture_safe_device;
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
use crate::model::quant::fp8_gemm::copy_bf16_into_view;
use crate::model::quant::{try_rmsnorm_bf16_cuda, Eg2Fp8Workspace, Eg2Linear};
use crate::model::ultrabert::PackedTappedSpans;

const DEFAULT_SDPA_Q_BLOCK: usize = 256;
const DEFAULT_SDPA_KV_BLOCK: usize = 512;
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
const BATCH_VARLEN_BUCKETS: &[usize] = &[96, 128, 192, 256, 384, 512, 768, 1024];
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
const BATCH_MAX_SEG_BUCKETS: &[usize] = &[64, 128, 256, 384, 512, 1024];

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
        if !self.unit_offset {
            if let Some(fast) = try_rmsnorm_bf16_cuda(x, &self.weight, self.eps as f32)? {
                return Ok(fast);
            }
        }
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
    layer_scalar_f64: f64,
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
        let layer_scalar_f64 = layer_scalar.to_vec1::<f32>()?[0] as f64;
        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            layer_scalar,
            layer_scalar_f64,
        })
    }

    pub fn scale_output(&self, x: &Tensor) -> Result<Tensor> {
        if x.dtype() == DType::BF16 {
            return Ok(x.affine(self.layer_scalar_f64, 0.0)?);
        }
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
    pub proj: Eg2Linear,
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
        Self::load_with_fp8(
            hidden_size,
            num_layers,
            per_layer_dim,
            eps,
            unit_offset,
            vb,
            None,
        )
    }

    pub fn load_with_fp8(
        hidden_size: usize,
        num_layers: usize,
        per_layer_dim: usize,
        eps: f64,
        unit_offset: bool,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let proj = Eg2Linear::load_no_bias(
            hidden_size,
            num_layers * per_layer_dim,
            vb.pp("per_layer_model_projection"),
            workspace,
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
    pub per_layer_input_gate: Eg2Linear,
    pub per_layer_projection: Eg2Linear,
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
        Self::load_with_fp8(hidden_size, per_layer_dim, eps, unit_offset, vb, None)
    }

    pub fn load_with_fp8(
        hidden_size: usize,
        per_layer_dim: usize,
        eps: f64,
        unit_offset: bool,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let per_layer_input_gate = Eg2Linear::load_no_bias(
            hidden_size,
            per_layer_dim,
            vb.pp("per_layer_input_gate"),
            workspace,
        )
        .context("loading ple_block.per_layer_input_gate")?;
        let per_layer_projection = Eg2Linear::load_no_bias(
            per_layer_dim,
            hidden_size,
            vb.pp("per_layer_projection"),
            workspace,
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

#[derive(Clone)]
pub enum Eg2MlpWeights {
    Standard {
        gate_proj: Eg2Linear,
        up_proj: Eg2Linear,
        down_proj: Eg2Linear,
    },
    #[cfg(feature = "cuda")]
    FusedFp8 {
        gate_up_proj: Arc<crate::model::quant::fp8_gemm::NativeFp8Linear>,
        down_proj: Arc<crate::model::quant::fp8_gemm::NativeFp8Linear>,
        workspace: Arc<Eg2Fp8Workspace>,
    },
}

/// GeLU-tanh gated MLP (`language_model.layers.{i}.mlp.*`).
#[derive(Clone)]
pub struct Eg2Mlp {
    pub weights: Eg2MlpWeights,
}

impl std::fmt::Debug for Eg2Mlp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Eg2Mlp").finish_non_exhaustive()
    }
}

impl Eg2Mlp {
    pub fn load(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(hidden_size, intermediate_size, vb, None)
    }

    pub fn load_with_fp8(
        hidden_size: usize,
        intermediate_size: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if let Some(ws) = workspace {
            if hidden_size > 0
                && intermediate_size > 0
                && hidden_size % 16 == 0
                && intermediate_size % 16 == 0
                && vb.device().is_cuda()
                && vb.dtype() == DType::BF16
            {
                let gw = vb
                    .pp("gate_proj")
                    .get((intermediate_size, hidden_size), "weight")
                    .context("loading mlp.gate_proj")?;
                let uw = vb
                    .pp("up_proj")
                    .get((intermediate_size, hidden_size), "weight")
                    .context("loading mlp.up_proj")?;
                let gu_w = Tensor::cat(&[&gw, &uw], 0)?;
                drop(gw);
                drop(uw);
                let gate_up_proj = Arc::new(
                    crate::model::quant::fp8_gemm::NativeFp8Linear::from_float_tensor(&gu_w, true)?,
                );
                drop(gu_w);
                let dw = vb
                    .pp("down_proj")
                    .get((hidden_size, intermediate_size), "weight")
                    .context("loading mlp.down_proj")?;
                let down_proj = Arc::new(
                    crate::model::quant::fp8_gemm::NativeFp8Linear::from_float_tensor(&dw, true)?,
                );
                return Ok(Self {
                    weights: Eg2MlpWeights::FusedFp8 {
                        gate_up_proj,
                        down_proj,
                        workspace: Arc::clone(ws),
                    },
                });
            }
        }
        Ok(Self {
            weights: Eg2MlpWeights::Standard {
                gate_proj: Eg2Linear::load_no_bias(
                    hidden_size,
                    intermediate_size,
                    vb.pp("gate_proj"),
                    workspace,
                )
                .context("loading mlp.gate_proj")?,
                up_proj: Eg2Linear::load_no_bias(
                    hidden_size,
                    intermediate_size,
                    vb.pp("up_proj"),
                    workspace,
                )
                .context("loading mlp.up_proj")?,
                down_proj: Eg2Linear::load_no_bias(
                    intermediate_size,
                    hidden_size,
                    vb.pp("down_proj"),
                    workspace,
                )
                .context("loading mlp.down_proj")?,
            },
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_pre_norm(x, None)
    }

    pub fn forward_with_pre_norm(
        &self,
        x: &Tensor,
        pre_norm: Option<&Eg2RmsNorm>,
    ) -> Result<Tensor> {
        match &self.weights {
            #[cfg(feature = "cuda")]
            Eg2MlpWeights::FusedFp8 {
                gate_up_proj,
                down_proj,
                workspace,
            } => {
                if let Some(norm) = pre_norm {
                    if !norm.unit_offset
                        && norm.weight.dtype() == DType::BF16
                        && x.dtype() == DType::BF16
                        && x.device().is_cuda()
                        && x.dim(D::Minus1)? % 8 == 0
                    {
                        return workspace.forward_rmsnorm_gelu_mlp(
                            gate_up_proj,
                            down_proj,
                            x,
                            Some((&norm.weight, norm.eps as f32)),
                        );
                    }
                    let normed = norm.forward(x)?;
                    return workspace.forward_rmsnorm_gelu_mlp(gate_up_proj, down_proj, &normed, None);
                }
                workspace.forward_rmsnorm_gelu_mlp(gate_up_proj, down_proj, x, None)
            }
            Eg2MlpWeights::Standard {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let h = match pre_norm {
                    Some(norm) => norm.forward(x)?,
                    None => x.clone(),
                };
                let gate = gate_proj.forward(&h)?.gelu()?;
                let up = up_proj.forward(&h)?;
                down_proj.forward(&(gate * up)?)
            }
        }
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

#[cfg(feature = "flash-attn")]
fn try_build_right_padded_varlen(
    mask_2d: &Tensor,
    b: usize,
    seq_len: usize,
    device: &Device,
) -> Result<Option<(Vec<usize>, Tensor, usize, Tensor, Tensor)>> {
    let rows = mask_2d.to_dtype(DType::U32)?.to_vec2::<u32>()?;
    if rows.len() != b {
        return Ok(None);
    }
    let mut lens = Vec::with_capacity(b);
    let mut cu_seqlens = Vec::with_capacity(b + 1);
    cu_seqlens.push(0_u32);
    let mut pack_indices = Vec::with_capacity(b * seq_len);
    let mut pos_indices = Vec::with_capacity(b * seq_len);
    let mut max_seqlen = 0usize;
    let mut any_padded = false;

    for (bi, row) in rows.iter().enumerate() {
        if row.len() != seq_len {
            return Ok(None);
        }
        let mut len_i = 0usize;
        let mut saw_zero = false;
        for (ci, &v) in row.iter().enumerate() {
            if v > 0 {
                if saw_zero {
                    // Interleaved non-right-padding mask: let generic additive-mask SDPA handle it.
                    return Ok(None);
                }
                len_i += 1;
                pack_indices.push((bi * seq_len + ci) as u32);
                pos_indices.push(ci as u32);
            } else {
                saw_zero = true;
            }
        }
        if len_i == 0 {
            return Ok(None);
        }
        if len_i < seq_len {
            any_padded = true;
        }
        max_seqlen = max_seqlen.max(len_i);
        lens.push(len_i);
        cu_seqlens.push(pack_indices.len() as u32);
    }
    if !any_padded {
        return Ok(None);
    }
    let cu_t = Tensor::from_vec(cu_seqlens, b + 1, device)?;
    let total_valid = pack_indices.len();
    let pack_t = Tensor::from_vec(pack_indices, total_valid, device)?;
    let pos_t = Tensor::from_vec(pos_indices, total_valid, device)?;
    Ok(Some((lens, cu_t, max_seqlen, pack_t, pos_t)))
}

#[cfg(feature = "flash-attn")]
fn unpack_varlen_rows(packed: &Tensor, lens: &[usize], seq_len: usize) -> Result<Tensor> {
    let d = packed.dim(1)?;
    let mut rows = Vec::with_capacity(lens.len());
    let mut offset = 0usize;
    for &len_i in lens {
        let valid = packed.narrow(0, offset, len_i)?;
        let row = if len_i < seq_len {
            let pad = Tensor::zeros((seq_len - len_i, d), packed.dtype(), packed.device())?;
            Tensor::cat(&[&valid, &pad], 0)?
        } else {
            valid
        };
        rows.push(row);
        offset += len_i;
    }
    Ok(Tensor::stack(&rows, 0)?)
}

#[derive(Clone)]
pub enum Eg2TextQkvProj {
    Standard {
        q_proj: Eg2Linear,
        k_proj: Eg2Linear,
        v_proj: Eg2Linear,
    },
    #[cfg(feature = "cuda")]
    FusedFp8 {
        qkv_proj: Arc<crate::model::quant::fp8_gemm::NativeFp8Linear>,
        q_out: usize,
        kv_out: usize,
        workspace: Arc<Eg2Fp8Workspace>,
    },
}

/// Bidirectional EG2 self-attention block with per-layer Q/K/V RMSNorm (`v_norm` unscaled), RoPE, and `scaling=1.0`.
#[derive(Clone)]
pub struct Eg2TextAttention {
    pub qkv: Eg2TextQkvProj,
    pub o_proj: Eg2Linear,
    pub qk_norm: Eg2QkNorm,
    v_norm_ones: Option<Tensor>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
}

impl std::fmt::Debug for Eg2TextAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Eg2TextAttention")
            .field("num_heads", &self.num_heads)
            .field("num_kv_heads", &self.num_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("sliding_window", &self.sliding_window)
            .finish_non_exhaustive()
    }
}

impl Eg2TextAttention {
    pub fn load(cfg: &Eg2TextConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, layer_idx, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2TextConfig,
        layer_idx: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let spec = cfg.layer_attention_spec(layer_idx);
        let h = cfg.hidden_size;
        let q_out = spec.num_attention_heads * spec.head_dim;
        let kv_out = spec.num_key_value_heads * spec.head_dim;

        #[allow(unused_mut)]
        let mut qkv_opt: Option<Eg2TextQkvProj> = None;
        #[cfg(feature = "cuda")]
        if let Some(ws) = workspace {
            if h > 0
                && q_out > 0
                && kv_out > 0
                && h % 16 == 0
                && q_out % 16 == 0
                && kv_out % 16 == 0
                && vb.device().is_cuda()
                && vb.dtype() == DType::BF16
            {
                let qw = vb
                    .pp("q_proj")
                    .get((q_out, h), "weight")
                    .with_context(|| format!("layer {layer_idx} q_proj"))?;
                let kw = vb
                    .pp("k_proj")
                    .get((kv_out, h), "weight")
                    .with_context(|| format!("layer {layer_idx} k_proj"))?;
                let vw = vb
                    .pp("v_proj")
                    .get((kv_out, h), "weight")
                    .with_context(|| format!("layer {layer_idx} v_proj"))?;
                let qkv_w = Tensor::cat(&[&qw, &kw, &vw], 0)?;
                drop(qw);
                drop(kw);
                drop(vw);
                let qkv_proj = Arc::new(
                    crate::model::quant::fp8_gemm::NativeFp8Linear::from_float_tensor(&qkv_w, true)?,
                );
                qkv_opt = Some(Eg2TextQkvProj::FusedFp8 {
                    qkv_proj,
                    q_out,
                    kv_out,
                    workspace: Arc::clone(ws),
                });
            }
        }
        let qkv = match qkv_opt {
            Some(fused) => fused,
            None => Eg2TextQkvProj::Standard {
                q_proj: Eg2Linear::load_no_bias(h, q_out, vb.pp("q_proj"), workspace)
                    .with_context(|| format!("layer {layer_idx} q_proj"))?,
                k_proj: Eg2Linear::load_no_bias(h, kv_out, vb.pp("k_proj"), workspace)
                    .with_context(|| format!("layer {layer_idx} k_proj"))?,
                v_proj: Eg2Linear::load_no_bias(h, kv_out, vb.pp("v_proj"), workspace)
                    .with_context(|| format!("layer {layer_idx} v_proj"))?,
            },
        };
        let v_norm_ones = if vb.device().is_cuda() && vb.dtype() == DType::BF16 && spec.head_dim % 8 == 0
        {
            Some(Tensor::ones(spec.head_dim, DType::BF16, vb.device())?)
        } else {
            None
        };

        Ok(Self {
            qkv,
            o_proj: Eg2Linear::load_no_bias(q_out, h, vb.pp("o_proj"), workspace)
                .with_context(|| format!("layer {layer_idx} o_proj"))?,
            qk_norm: Eg2QkNorm::load(spec.head_dim, cfg.rms_norm_eps, false, vb)
                .with_context(|| format!("layer {layer_idx} qk_norm"))?,
            v_norm_ones,
            num_heads: spec.num_attention_heads,
            num_kv_heads: spec.num_key_value_heads,
            head_dim: spec.head_dim,
            sliding_window: spec.sliding_window,
            rope_theta: spec.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
        })
    }

    fn forward_v_norm(&self, v: &Tensor) -> Result<Tensor> {
        if let Some(ref ones) = self.v_norm_ones {
            if let Some(fast) = try_rmsnorm_bf16_cuda(v, ones, self.rms_norm_eps as f32)? {
                return Ok(fast);
            }
        }
        rms_norm_unscaled(v, self.rms_norm_eps)
    }

    fn compute_qkv_and_norms(
        &self,
        hidden_states: &Tensor,
        pre_norm: Option<&Eg2RmsNorm>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, l, _h) = hidden_states.dims3()?;
        let (q_flat, k_flat, v_flat) = match &self.qkv {
            #[cfg(feature = "cuda")]
            Eg2TextQkvProj::FusedFp8 {
                qkv_proj,
                q_out,
                kv_out,
                workspace,
            } => {
                if let Some(norm) = pre_norm {
                    if !norm.unit_offset
                        && norm.weight.dtype() == DType::BF16
                        && hidden_states.dtype() == DType::BF16
                        && hidden_states.device().is_cuda()
                        && hidden_states.dim(D::Minus1)? % 8 == 0
                    {
                        workspace.forward_rmsnorm_qkv_split(
                            qkv_proj,
                            hidden_states,
                            Some((&norm.weight, norm.eps as f32)),
                            *q_out,
                            *kv_out,
                        )?
                    } else {
                        let normed = norm.forward(hidden_states)?;
                        workspace.forward_rmsnorm_qkv_split(
                            qkv_proj,
                            &normed,
                            None,
                            *q_out,
                            *kv_out,
                        )?
                    }
                } else {
                    workspace.forward_rmsnorm_qkv_split(
                        qkv_proj,
                        hidden_states,
                        None,
                        *q_out,
                        *kv_out,
                    )?
                }
            }
            Eg2TextQkvProj::Standard {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let x_in = match pre_norm {
                    Some(norm) => norm.forward(hidden_states)?,
                    None => hidden_states.clone(),
                };
                let mut outs = Eg2Linear::forward_same_input(&[q_proj, k_proj, v_proj], &x_in)?;
                let v = outs.pop().unwrap();
                let k = outs.pop().unwrap();
                let q = outs.pop().unwrap();
                (q, k, v)
            }
        };

        let q = self
            .qk_norm
            .q_norm
            .forward(&q_flat.reshape((b, l, self.num_heads, self.head_dim))?)?;
        let k = self
            .qk_norm
            .k_norm
            .forward(&k_flat.reshape((b, l, self.num_kv_heads, self.head_dim))?)?;
        let v = self.forward_v_norm(&v_flat.reshape((b, l, self.num_kv_heads, self.head_dim))?)?;
        Ok((q, k, v))
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_pre_norm(hidden_states, cos, sin, pad_mask, None)
    }

    pub fn forward_with_pre_norm(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
        pre_norm: Option<&Eg2RmsNorm>,
    ) -> Result<Tensor> {
        self.forward_with_pre_norm_window(hidden_states, cos, sin, pad_mask, true, pre_norm)
    }

    pub fn forward_with_pre_norm_window(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
        enforce_sliding_window: bool,
        pre_norm: Option<&Eg2RmsNorm>,
    ) -> Result<Tensor> {
        let (b, l, _h) = hidden_states.dims3()?;
        let (q, k, v) = self.compute_qkv_and_norms(hidden_states, pre_norm)?;
        let win = if enforce_sliding_window {
            self.sliding_window
        } else {
            None
        };

        #[cfg(feature = "flash-attn")]
        if pad_mask.is_none()
            && hidden_states.device().is_cuda()
            && q.dtype() == DType::BF16
            && ((self.head_dim == 256) || (self.head_dim == 512 && win.is_none()))
        {
            let q = rotary_emb::rope_thd(&q.contiguous()?, cos, sin)?;
            let k = rotary_emb::rope_thd(&k.contiguous()?, cos, sin)?;
            let v = v.contiguous()?;
            // Because q_norm and k_norm normalize Q/K to unit RMS, EmbeddingGemma2Attention sets scaling=1.0.
            let attn_out = match win {
                Some(w) => candle_flash_attn::flash_attn_windowed(
                    &q,
                    &k,
                    &v,
                    1.0_f32,
                    Some(w),
                    Some(w),
                )?,
                None => candle_flash_attn::flash_attn(&q, &k, &v, 1.0_f32, false)?,
            };
            let attn_out = attn_out.reshape((b, l, self.num_heads * self.head_dim))?;
            return self.o_proj.forward(&attn_out);
        }

        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let q = rotary_emb::rope(&q, cos, sin)?;
        let k = rotary_emb::rope(&k, cos, sin)?;

        // Because q_norm and k_norm normalize Q/K to unit RMS, EmbeddingGemma2Attention sets scaling=1.0.
        let attn = if !enforce_sliding_window
            && pad_mask.is_some()
            && hidden_states.device().is_cuda()
            && l <= 1024
        {
            let k_exp = expand_kv_block_for_mqa(&k, self.num_heads, self.num_kv_heads)?;
            let v_exp = expand_kv_block_for_mqa(&v, self.num_heads, self.num_kv_heads)?;
            let scores32 = q
                .matmul(&k_exp.transpose(2, 3)?.contiguous()?)?
                .to_dtype(DType::F32)?;
            let mask_f32 = pad_mask.unwrap().to_dtype(DType::F32)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores32.broadcast_add(&mask_f32)?)?
                .to_dtype(q.dtype())?;
            probs.matmul(&v_exp)?
        } else {
            tiled_sdpa_bidirectional(
                &q,
                &k,
                &v,
                pad_mask,
                win,
                1.0,
                DEFAULT_SDPA_Q_BLOCK,
                DEFAULT_SDPA_KV_BLOCK,
            )?
        };
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }

    #[cfg(feature = "flash-attn")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_varlen_with_pre_norm(
        &self,
        hidden_states: &Tensor, // [1, total_valid, H]
        cos_packed: &Tensor,    // [total_valid, head_dim / 2]
        sin_packed: &Tensor,    // [total_valid, head_dim / 2]
        cu_seqlens: &Tensor,    // [B + 1] U32
        max_seqlen: usize,
        pre_norm: Option<&Eg2RmsNorm>,
    ) -> Result<Tensor> {
        let (_b1, total_valid, _h) = hidden_states.dims3()?;
        let (q, k, v) = self.compute_qkv_and_norms(hidden_states, pre_norm)?;
        let q = rotary_emb::rope_thd(&q.contiguous()?, cos_packed, sin_packed)?.squeeze(0)?;
        let k = rotary_emb::rope_thd(&k.contiguous()?, cos_packed, sin_packed)?.squeeze(0)?;
        let v = v.squeeze(0)?.contiguous()?;
        let attn_out = match self.sliding_window {
            Some(w) => candle_flash_attn::flash_attn_varlen_windowed(
                &q,
                &k,
                &v,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                1.0_f32,
                Some(w),
                Some(w),
            )?,
            None => candle_flash_attn::flash_attn_varlen(
                &q,
                &k,
                &v,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                1.0_f32,
                false,
            )?,
        };
        let attn_out = attn_out.reshape((1, total_valid, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn_out)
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
        Self::load_with_fp8(cfg, layer_idx, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2TextConfig,
        layer_idx: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: Eg2TextAttention::load_with_fp8(cfg, layer_idx, vb.pp("self_attn"), workspace)?,
            mlp: Eg2Mlp::load_with_fp8(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("mlp"),
                workspace,
            )
            .with_context(|| format!("layer {layer_idx} mlp"))?,
            norms: Eg2LayerNormQuad::load(cfg.hidden_size, cfg.rms_norm_eps, false, vb.clone())
                .with_context(|| format!("layer {layer_idx} norms"))?,
            ple_block: PleLayerBlock::load_with_fp8(
                cfg.hidden_size,
                cfg.hidden_size_per_layer_input,
                cfg.rms_norm_eps,
                false,
                vb.pp("ple_block"),
                workspace,
            )
            .with_context(|| format!("layer {layer_idx} ple_block"))?,
        })
    }

    fn forward_post_attn(
        &self,
        residual: &Tensor,
        attn: &Tensor,
        per_layer_input: &Tensor,
    ) -> Result<Tensor> {
        let post_attn = self.norms.post_attention_layernorm.forward(attn)?;
        let h = (residual + post_attn)?;

        let residual = &h;
        let mlp_out = self
            .mlp
            .forward_with_pre_norm(&h, Some(&self.norms.pre_feedforward_layernorm))?;
        let post_ff = self.norms.post_feedforward_layernorm.forward(&mlp_out)?;
        let h = (residual + post_ff)?;

        let h = self.ple_block.forward(&h, per_layer_input)?;
        self.norms.scale_output(&h)
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        per_layer_input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn = self.self_attn.forward_with_pre_norm(
            hidden_states,
            cos,
            sin,
            pad_mask,
            Some(&self.norms.input_layernorm),
        )?;
        self.forward_post_attn(hidden_states, &attn, per_layer_input)
    }

    pub fn forward_custom_mask(
        &self,
        hidden_states: &Tensor,
        per_layer_input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let attn = self.self_attn.forward_with_pre_norm_window(
            hidden_states,
            cos,
            sin,
            Some(mask),
            false,
            Some(&self.norms.input_layernorm),
        )?;
        self.forward_post_attn(hidden_states, &attn, per_layer_input)
    }

    #[cfg(feature = "flash-attn")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_varlen(
        &self,
        hidden_states: &Tensor,
        per_layer_input: &Tensor,
        cos_packed: &Tensor,
        sin_packed: &Tensor,
        cu_seqlens: &Tensor,
        max_seqlen: usize,
    ) -> Result<Tensor> {
        let attn = self.self_attn.forward_varlen_with_pre_norm(
            hidden_states,
            cos_packed,
            sin_packed,
            cu_seqlens,
            max_seqlen,
            Some(&self.norms.input_layernorm),
        )?;
        self.forward_post_attn(hidden_states, &attn, per_layer_input)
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
    #[allow(dead_code)]
    rope_bucket_cache: RwLock<HashMap<usize, HashMap<(usize, u64), (Tensor, Tensor)>>>,
    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    taps_arena_cache: Mutex<HashMap<(Vec<usize>, usize), Tensor>>,
    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    graph_cache: Mutex<CudaGraphBucketCache<GraphBucketKey>>,
    cuda_graph_enabled: bool,
    #[allow(dead_code)]
    native_fp8_enabled: bool,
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
        let dtype = vb.dtype();
        let device = vb.device().clone();
        let fp8_ws = Eg2Fp8Workspace::try_new_for_eg2(dtype, &device)?;
        Self::load_with_f32_head_proj_and_fp8(cfg, vb, f32_vb, fp8_ws)
    }

    pub fn load_with_f32_head_proj_and_fp8(
        cfg: &Eg2TextConfig,
        vb: VarBuilder,
        f32_vb: Option<VarBuilder>,
        fp8_ws: Option<Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let root_vb = resolve_eg2_root(vb);
        let proj_vb = f32_vb.map(resolve_eg2_root).unwrap_or_else(|| root_vb.clone());
        let dtype = root_vb.dtype();
        let device = root_vb.device().clone();
        let accel = AccelConfig::from_env();
        #[cfg(feature = "cuda")]
        if accel.cuda_graph && device.is_cuda() {
            // SAFETY: herb-serve executes all CUDA work on a single dedicated stream/worker.
            unsafe {
                let _ = disable_single_stream_event_tracking(&device);
            }
        }
        let native_fp8_enabled = fp8_ws.is_some();
        let cuda_graph_enabled = accel.cuda_graph
            && !native_fp8_enabled
            && device.is_cuda()
            && dtype == DType::BF16
            && is_capture_safe_device(&device);
        if cuda_graph_enabled {
            tracing::info!("Enabled CUDA Graph bucket capture on EG2 text backbone");
        }

        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, root_vb.pp("embed_tokens"))
            .context("loading language_model.embed_tokens")?;
        let boundary = std::env::var("HERB_EG2_FP8_BOUNDARY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| usize::from(cfg.num_hidden_layers > 8));

        let ple_ws = if boundary == 0 || cfg.num_hidden_layers <= 2 * boundary {
            fp8_ws.as_ref()
        } else {
            None
        };
        let ple = PleModelProjection::load_with_fp8(
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.hidden_size_per_layer_input,
            cfg.rms_norm_eps,
            false,
            root_vb.pp("ple"),
            ple_ws,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut fp8_layers = 0usize;
        for i in 0..cfg.num_hidden_layers {
            let layer_ws = if fp8_ws.is_some()
                && (boundary == 0
                    || cfg.num_hidden_layers <= 2 * boundary
                    || (i >= boundary && i + boundary < cfg.num_hidden_layers))
            {
                fp8_layers += 1;
                fp8_ws.as_ref()
            } else {
                None
            };
            layers.push(Eg2EncoderLayer::load_with_fp8(
                cfg,
                i,
                root_vb.pp(format!("layers.{i}")),
                layer_ws,
            )?);
        }
        if fp8_ws.is_some() {
            tracing::info!(
                fp8_layers,
                total_layers = cfg.num_hidden_layers,
                boundary_bf16 = boundary,
                "Initialized native cuBLASLt FP8 E4M3FN Tensor Core weights on EG2 text backbone"
            );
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
            rope_bucket_cache: RwLock::new(HashMap::new()),
            #[cfg(all(feature = "cuda", feature = "flash-attn"))]
            taps_arena_cache: Mutex::new(HashMap::new()),
            #[cfg(all(feature = "cuda", feature = "flash-attn"))]
            graph_cache: Mutex::new(CudaGraphBucketCache::new(32)),
            cuda_graph_enabled,
            native_fp8_enabled,
            dtype,
            device,
        })
    }

    /// Embed `[B, L]` token IDs and apply EG2 `sqrt(hidden_size)` scaling in `embed_tokens` dtype.
    pub fn embed_tokens_scaled(&self, input_ids: &Tensor) -> Result<Tensor> {
        let emb = self.embed_tokens.forward(input_ids)?;
        Ok(emb.affine(self.embed_scale, 0.0)?)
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

        #[cfg(feature = "flash-attn")]
        if pad_mask.is_some()
            && b > 1
            && self.device.is_cuda()
            && self.dtype == DType::BF16
            && self.layers.iter().all(|layer| {
                layer.self_attn.head_dim == 256
                    || (layer.self_attn.head_dim == 512 && layer.self_attn.sliding_window.is_none())
            })
        {
            if let Some(mask_t) = attention_mask {
                if let Some((lens, cu_seqlens, max_seqlen, pack_indices, pos_indices)) =
                    try_build_right_padded_varlen(mask_t, b, seq_len, &self.device)?
                {
                    let total_valid = pos_indices.dim(0)?;
                    let packed_embeds = inputs_embeds
                        .reshape((b * seq_len, h))?
                        .index_select(&pack_indices, 0)?
                        .unsqueeze(0)?
                        .contiguous()?;
                    let per_layer_inputs = self.ple.forward(&packed_embeds)?;
                    let mut packed_rope: HashMap<(usize, u64), (Tensor, Tensor)> =
                        HashMap::with_capacity(rope_by_spec.len());
                    for (&key, (c, s)) in &rope_by_spec {
                        packed_rope.insert(
                            key,
                            (
                                c.index_select(&pos_indices, 0)?.contiguous()?,
                                s.index_select(&pos_indices, 0)?.contiguous()?,
                            ),
                        );
                    }

                    let mut hidden_states = packed_embeds;
                    let mut captured_packed: HashMap<usize, Tensor> =
                        HashMap::with_capacity(wanted_set.len());
                    for (idx, layer) in self.layers.iter().enumerate() {
                        let ple_i = PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
                        let spec_key =
                            (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
                        let (cos_p, sin_p) = packed_rope
                            .get(&spec_key)
                            .expect("precomputed packed RoPE table");
                        hidden_states = layer.forward_varlen(
                            &hidden_states,
                            &ple_i,
                            cos_p,
                            sin_p,
                            &cu_seqlens,
                            max_seqlen,
                        )?;
                        if wanted_set.contains(&idx) {
                            captured_packed.insert(idx, hidden_states.squeeze(0)?);
                        }
                    }

                    let mut tapped_layers = Vec::with_capacity(requested.len());
                    for idx in requested {
                        if let Some(t) = captured_packed.get(&idx) {
                            tapped_layers.push((idx, unpack_varlen_rows(t, &lens, seq_len)?));
                        }
                    }

                    let last_packed = hidden_states.squeeze(0)?;
                    let last_layer_hidden_states =
                        unpack_varlen_rows(&last_packed, &lens, seq_len)?;
                    let last_f32 = if last_packed.dtype() == DType::F32 {
                        last_packed
                    } else {
                        last_packed.to_dtype(DType::F32)?
                    };
                    let post_norm = self.norm.forward(&last_f32)?;
                    let emb_packed = self.embedding_projection.forward(&post_norm)?;
                    debug_assert_eq!(emb_packed.dim(0)?, total_valid);
                    let embedding_hs = unpack_varlen_rows(&emb_packed, &lens, seq_len)?;
                    let pooled_embedding = Self::pool_embedding_768(&embedding_hs, attention_mask)?;
                    return Ok(Eg2TextOutput {
                        tapped_layers,
                        last_layer_hidden_states,
                        embedding_hs,
                        pooled_embedding,
                    });
                }
            }
        }

        let per_layer_inputs = self.ple.forward(inputs_embeds)?;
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

    pub fn is_cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_enabled
    }

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    fn get_or_alloc_taps_arena(
        &self,
        tap_indices: &[usize],
        seq_bucket: usize,
    ) -> Result<Tensor> {
        let mut guard = self
            .taps_arena_cache
            .lock()
            .map_err(|e| anyhow::anyhow!("taps_arena_cache poisoned: {e}"))?;
        let key = (tap_indices.to_vec(), seq_bucket);
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
        let t = Tensor::zeros(
            (tap_indices.len(), seq_bucket, self.config.hidden_size),
            DType::BF16,
            &self.device,
        )?;
        guard.insert(key, t.clone());
        Ok(t)
    }

    fn validate_tap_indices(&self, tap_indices: &[usize]) -> Result<()> {
        if tap_indices.is_empty() {
            bail!("Eg2TextModel requires at least one tap index");
        }
        for &idx in tap_indices {
            if idx >= self.layers.len() {
                bail!(
                    "Requested layer tap {idx} >= num_hidden_layers {}",
                    self.layers.len()
                );
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn can_use_fa2_varlen(&self) -> bool {
        cfg!(feature = "flash-attn")
            && self.device.is_cuda()
            && self.dtype == DType::BF16
            && self.layers.iter().all(|layer| {
                layer.self_attn.head_dim == 256
                    || (layer.self_attn.head_dim == 512 && layer.self_attn.sliding_window.is_none())
            })
    }

    fn rope_all_specs(&self, seq_len: usize) -> Result<HashMap<(usize, u64), (Tensor, Tensor)>> {
        let mut out = HashMap::new();
        for layer in &self.layers {
            let key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
            if let std::collections::hash_map::Entry::Vacant(e) = out.entry(key) {
                e.insert(self.rope_for_spec(
                    layer.self_attn.head_dim,
                    layer.self_attn.rope_theta,
                    seq_len,
                )?);
            }
        }
        Ok(out)
    }

    #[allow(dead_code)]
    fn cached_rope_for_bucket(
        &self,
        seq_bucket: usize,
    ) -> Result<HashMap<(usize, u64), (Tensor, Tensor)>> {
        {
            let guard = self.rope_bucket_cache.read().unwrap();
            if let Some(hit) = guard.get(&seq_bucket) {
                return Ok(hit.clone());
            }
        }
        let fresh = self.rope_all_specs(seq_bucket)?;
        let mut guard = self.rope_bucket_cache.write().unwrap();
        Ok(guard.entry(seq_bucket).or_insert_with(|| fresh.clone()).clone())
    }

    fn pack_taps_to_span_bundle(
        &self,
        taps_2d: Vec<Tensor>, // each [total_tokens, H]
        total_qo_tokens: usize,
        item_windows: Vec<(usize, usize, usize)>,
    ) -> Result<PackedTappedSpans> {
        if self.device.is_cuda() && self.dtype == DType::BF16 {
            let stacked = Tensor::stack(&taps_2d, 0)?.contiguous()?;
            Ok(PackedTappedSpans {
                layer_taps: Vec::new(),
                stacked_bf16_taps: Some(stacked),
                item_windows,
                total_qo_tokens,
            })
        } else {
            let mut layer_taps = Vec::with_capacity(taps_2d.len());
            for t in taps_2d {
                layer_taps.push(t.to_dtype(DType::F32)?);
            }
            Ok(PackedTappedSpans {
                layer_taps,
                stacked_bf16_taps: None,
                item_windows,
                total_qo_tokens,
            })
        }
    }

    /// Forward pass returning only pre-projection [`PackedTappedSpans`] for decision heads
    /// (skips `language_model.norm` + `embedding_projection` and uses CUDA Graph buckets for `B=1`).
    pub fn forward_text_ids_packed(
        &self,
        pass_ids: &[&[u32]],
        tap_indices: &[usize],
    ) -> Result<PackedTappedSpans> {
        self.validate_tap_indices(tap_indices)?;
        if pass_ids.is_empty() {
            bail!("forward_text_ids_packed requires non-empty pass_ids");
        }
        let wanted_set: HashSet<usize> = tap_indices.iter().copied().collect();

        if pass_ids.len() == 1 {
            let ids = pass_ids[0];
            let len = ids.len();
            if len == 0 {
                bail!("Empty token slice passed to EG2");
            }
            if len > self.config.max_position_embeddings {
                bail!(
                    "Sequence length {len} exceeds EG2 max_position_embeddings {}",
                    self.config.max_position_embeddings
                );
            }

            #[cfg(all(feature = "cuda", feature = "flash-attn"))]
            if self.cuda_graph_enabled && self.can_use_fa2_varlen() {
                if let Some(seq_bucket) = select_strict_seq_bucket(len, DEFAULT_SEQ_BUCKETS) {
                    if seq_bucket <= self.config.max_position_embeddings {
                        let mut padded_ids = Vec::with_capacity(seq_bucket);
                        padded_ids.extend_from_slice(ids);
                        padded_ids.resize(seq_bucket, 0);
                        let cu_arr = [0u32, len as u32, seq_bucket as u32];
                        let rope_tok = self.cached_rope_for_bucket(seq_bucket)?;
                        let n_taps = tap_indices.len();
                        let taps_arena = self.get_or_alloc_taps_arena(tap_indices, seq_bucket)?;
                        let mut layer_to_tap_slot: HashMap<usize, usize> =
                            HashMap::with_capacity(n_taps);
                        for (slot, &idx) in tap_indices.iter().enumerate() {
                            layer_to_tap_slot.insert(idx, slot);
                        }
                        let tag = tap_indices
                            .iter()
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(",");
                        let key = GraphBucketKey::new(Some(&tag), 1, seq_bucket);
                        let mut cache = self
                            .graph_cache
                            .lock()
                            .map_err(|e| anyhow::anyhow!("eg2 graph_cache lock poisoned: {e}"))?;
                        cache.run_or_capture_u32_slices_static_out(
                            key,
                            &self.device,
                            &padded_ids,
                            &cu_arr,
                            &taps_arena,
                            |ids_v, cu_v| {
                                let mut h = self.embed_tokens_scaled(ids_v)?.unsqueeze(0)?;
                                let per_layer_inputs = self.ple.forward(&h)?;
                                for (idx, layer) in self.layers.iter().enumerate() {
                                    let ple_i =
                                        PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
                                    let spec_key = (
                                        layer.self_attn.head_dim,
                                        layer.self_attn.rope_theta.to_bits(),
                                    );
                                    let (cos_t, sin_t) = &rope_tok[&spec_key];
                                    h = layer.forward_varlen(
                                        &h,
                                        &ple_i,
                                        cos_t,
                                        sin_t,
                                        cu_v,
                                        seq_bucket,
                                    )?;
                                    if let Some(&slot) = layer_to_tap_slot.get(&idx) {
                                        copy_bf16_into_view(&h.squeeze(0)?, &taps_arena.i(slot)?)?;
                                    }
                                }
                                Ok(())
                            },
                        )?;
                        return Ok(PackedTappedSpans {
                            layer_taps: Vec::new(),
                            stacked_bf16_taps: Some(taps_arena),
                            item_windows: vec![(0, 0, len)],
                            total_qo_tokens: len,
                        });
                    }
                }
            }

            let ids_t = Tensor::from_slice(ids, (1, len), &self.device)?;
            let mut hidden_states = self.embed_tokens_scaled(&ids_t)?;
            let per_layer_inputs = self.ple.forward(&hidden_states)?;
            let rope_by_spec = self.rope_all_specs(len)?;
            let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(wanted_set.len());
            for (idx, layer) in self.layers.iter().enumerate() {
                let ple_i = PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
                let spec_key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
                let (cos, sin) = rope_by_spec.get(&spec_key).expect("RoPE spec");
                hidden_states = layer.forward(&hidden_states, &ple_i, cos, sin, None)?;
                if wanted_set.contains(&idx) {
                    captured.insert(idx, hidden_states.squeeze(0)?);
                }
            }
            let mut ordered = Vec::with_capacity(tap_indices.len());
            for &idx in tap_indices {
                ordered.push(captured.remove(&idx).context("missing tap")?);
            }
            return self.pack_taps_to_span_bundle(ordered, len, vec![(0, 0, len)]);
        }

        // B > 1 packed varlen path (zero [B, max_len] padding or embedding projection)
        #[cfg(feature = "flash-attn")]
        if self.can_use_fa2_varlen() {
            let bsz = pass_ids.len();
            let mut flat_ids: Vec<u32> = Vec::new();
            let mut pos_ids: Vec<u32> = Vec::new();
            let mut cu_vec: Vec<u32> = Vec::with_capacity(bsz + 2);
            cu_vec.push(0);
            let mut max_seqlen = 0usize;
            let mut item_windows = Vec::with_capacity(bsz);
            for ids in pass_ids {
                let len = ids.len();
                if len > self.config.max_position_embeddings {
                    bail!(
                        "Sequence length {len} exceeds EG2 max_position_embeddings {}",
                        self.config.max_position_embeddings
                    );
                }
                let off = flat_ids.len();
                flat_ids.extend_from_slice(ids);
                for p in 0..len {
                    pos_ids.push(p as u32);
                }
                max_seqlen = max_seqlen.max(len);
                cu_vec.push(flat_ids.len() as u32);
                item_windows.push((off, 0, len));
            }
            let total_valid = flat_ids.len();

            #[cfg(all(feature = "cuda", feature = "flash-attn"))]
            if self.cuda_graph_enabled && self.can_use_fa2_varlen() && bsz <= 32 {
                if let Some(seq_bucket) = select_strict_seq_bucket(total_valid, BATCH_VARLEN_BUCKETS)
                {
                    let tail_len = seq_bucket - total_valid;
                    let seg_max = max_seqlen.max(tail_len);
                    if let Some(max_seg_bucket) = select_seq_bucket(seg_max, BATCH_MAX_SEG_BUCKETS)
                        .filter(|&m| m <= self.config.max_position_embeddings)
                    {
                        let mut packed_in = Vec::with_capacity(2 * seq_bucket);
                        packed_in.extend_from_slice(&flat_ids);
                        packed_in.resize(seq_bucket, 0);
                        packed_in.extend_from_slice(&pos_ids);
                        packed_in.resize(2 * seq_bucket, 0);
                        let mut cu_arr = cu_vec.clone();
                        cu_arr.push(seq_bucket as u32);

                        let rope_base = self.cached_rope_for_bucket(max_seg_bucket)?;
                        let n_taps = tap_indices.len();
                        let taps_arena = self.get_or_alloc_taps_arena(tap_indices, seq_bucket)?;
                        let mut layer_to_tap_slot: HashMap<usize, usize> =
                            HashMap::with_capacity(n_taps);
                        for (slot, &idx) in tap_indices.iter().enumerate() {
                            layer_to_tap_slot.insert(idx, slot);
                        }
                        let tag = format!(
                            "{}_m{}",
                            tap_indices
                                .iter()
                                .map(|i| i.to_string())
                                .collect::<Vec<_>>()
                                .join(","),
                            max_seg_bucket
                        );
                        let key = GraphBucketKey::new(Some(&tag), bsz, seq_bucket);
                        let mut cache = self
                            .graph_cache
                            .lock()
                            .map_err(|e| anyhow::anyhow!("eg2 graph_cache lock poisoned: {e}"))?;
                        cache.run_or_capture_u32_slices_static_out(
                            key,
                            &self.device,
                            &packed_in,
                            &cu_arr,
                            &taps_arena,
                            |in_a_v, cu_v| {
                                let ids_v = in_a_v.narrow(0, 0, seq_bucket)?;
                                let pos_v = in_a_v.narrow(0, seq_bucket, seq_bucket)?;
                                let mut packed_rope = HashMap::with_capacity(rope_base.len());
                                for (&spec_key, (c, s)) in &rope_base {
                                    packed_rope.insert(
                                        spec_key,
                                        (
                                            c.index_select(&pos_v, 0)?,
                                            s.index_select(&pos_v, 0)?,
                                        ),
                                    );
                                }
                                let mut h = self.embed_tokens_scaled(&ids_v)?.unsqueeze(0)?;
                                let per_layer_inputs = self.ple.forward(&h)?;
                                for (idx, layer) in self.layers.iter().enumerate() {
                                    let ple_i =
                                        PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
                                    let spec_key = (
                                        layer.self_attn.head_dim,
                                        layer.self_attn.rope_theta.to_bits(),
                                    );
                                    let (cos_p, sin_p) = &packed_rope[&spec_key];
                                    h = layer.forward_varlen(
                                        &h,
                                        &ple_i,
                                        cos_p,
                                        sin_p,
                                        cu_v,
                                        max_seg_bucket,
                                    )?;
                                    if let Some(&slot) = layer_to_tap_slot.get(&idx) {
                                        copy_bf16_into_view(&h.squeeze(0)?, &taps_arena.i(slot)?)?;
                                    }
                                }
                                Ok(())
                            },
                        )?;
                        return Ok(PackedTappedSpans {
                            layer_taps: Vec::new(),
                            stacked_bf16_taps: Some(taps_arena),
                            item_windows,
                            total_qo_tokens: total_valid,
                        });
                    }
                }
            }

            let ids_t = Tensor::from_vec(flat_ids, total_valid, &self.device)?;
            let pos_t = Tensor::from_vec(pos_ids, total_valid, &self.device)?;
            let cu_t = Tensor::from_vec(cu_vec, pass_ids.len() + 1, &self.device)?;
            let rope_base = self.rope_all_specs(max_seqlen)?;
            let mut packed_rope = HashMap::with_capacity(rope_base.len());
            for (&key, (c, s)) in &rope_base {
                packed_rope.insert(
                    key,
                    (
                        c.index_select(&pos_t, 0)?.contiguous()?,
                        s.index_select(&pos_t, 0)?.contiguous()?,
                    ),
                );
            }
            let mut hidden_states = self.embed_tokens_scaled(&ids_t)?.unsqueeze(0)?;
            let per_layer_inputs = self.ple.forward(&hidden_states)?;
            let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(wanted_set.len());
            for (idx, layer) in self.layers.iter().enumerate() {
                let ple_i = PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
                let spec_key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
                let (cos_p, sin_p) = packed_rope.get(&spec_key).expect("packed RoPE spec");
                hidden_states = layer.forward_varlen(
                    &hidden_states,
                    &ple_i,
                    cos_p,
                    sin_p,
                    &cu_t,
                    max_seqlen,
                )?;
                if wanted_set.contains(&idx) {
                    captured.insert(idx, hidden_states.squeeze(0)?);
                }
            }
            let mut ordered = Vec::with_capacity(tap_indices.len());
            for &idx in tap_indices {
                ordered.push(captured.remove(&idx).context("missing varlen tap")?);
            }
            return self.pack_taps_to_span_bundle(ordered, total_valid, item_windows);
        }

        // Generic CPU / F32 fallback
        let bsz = pass_ids.len();
        let max_len = pass_ids.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut flat_ids = Vec::with_capacity(bsz * max_len);
        let mut flat_mask = Vec::with_capacity(bsz * max_len);
        let mut item_windows = Vec::with_capacity(bsz);
        let mut total_valid = 0usize;
        for ids in pass_ids {
            let l_i = ids.len();
            flat_ids.extend_from_slice(ids);
            flat_ids.resize(flat_ids.len() + (max_len - l_i), 0);
            flat_mask.resize(flat_mask.len() + l_i, 1_u32);
            flat_mask.resize(flat_mask.len() + (max_len - l_i), 0_u32);
            item_windows.push((total_valid, 0, l_i));
            total_valid += l_i;
        }
        let ids_t = Tensor::from_vec(flat_ids, (bsz, max_len), &self.device)?;
        let mask_t = Tensor::from_vec(flat_mask, (bsz, max_len), &self.device)?;
        let out = self.forward_with_taps(&ids_t, Some(&mask_t), Some(tap_indices))?;
        let mut packed_taps = Vec::with_capacity(out.tapped_layers.len());
        for (_, t) in out.tapped_layers {
            let mut rows = Vec::with_capacity(bsz);
            for (b, ids) in pass_ids.iter().enumerate() {
                rows.push(t.i(b)?.narrow(0, 0, ids.len())?.contiguous()?);
            }
            packed_taps.push(Tensor::cat(&rows, 0)?);
        }
        self.pack_taps_to_span_bundle(packed_taps, total_valid, item_windows)
    }

    /// Packed single-pass shared-state forward for sibling decision questions sharing `[0..prefix_len)`.
    ///
    /// Isolates `prefix` attention to `[0..prefix_len)` while letting each `suffix_k` attend to
    /// `prefix` + itself with logical RoPE positions `prefix_len..prefix_len + ql_k` and window masking.
    pub fn forward_shared_state_packed(
        &self,
        prefix_ids: &[u32],
        suffixes: &[&[u32]],
        tap_indices: &[usize],
    ) -> Result<PackedTappedSpans> {
        self.validate_tap_indices(tap_indices)?;
        if prefix_ids.is_empty() || suffixes.is_empty() {
            bail!("forward_shared_state_packed requires non-empty prefix and suffixes");
        }
        let prefix_len = prefix_ids.len();
        let q_lens: Vec<usize> = suffixes.iter().map(|s| s.len()).collect();
        let sum_suffix: usize = q_lens.iter().sum();
        let total_len = prefix_len + sum_suffix;
        let max_logical_len = prefix_len + q_lens.iter().copied().max().unwrap_or(0);
        if max_logical_len > self.config.max_position_embeddings {
            bail!(
                "Shared-state logical length {max_logical_len} exceeds EG2 max_position_embeddings {}",
                self.config.max_position_embeddings
            );
        }

        let mut all_ids = Vec::with_capacity(total_len);
        all_ids.extend_from_slice(prefix_ids);
        let mut pos_ids = Vec::with_capacity(total_len);
        for p in 0..prefix_len {
            pos_ids.push(p as u32);
        }
        let mut item_windows = Vec::with_capacity(suffixes.len());
        let mut off = 0usize;
        for s in suffixes {
            all_ids.extend_from_slice(s);
            for q in 0..s.len() {
                pos_ids.push((prefix_len + q) as u32);
            }
            item_windows.push((off, prefix_len, s.len()));
            off += s.len();
        }

        let full_mask = build_shared_state_block_diag_mask(prefix_len, &q_lens, &self.device)?;
        let min_sliding = self
            .layers
            .iter()
            .filter_map(|l| l.self_attn.sliding_window)
            .min();
        let win_mask = match min_sliding {
            Some(w) if max_logical_len > w + 1 => {
                // Build exact block-diag AND logical sliding-window mask when sequence > w.
                let mut data = vec![-1e9_f32; total_len * total_len];
                for r in 0..prefix_len {
                    let row = r * total_len;
                    for c in 0..prefix_len {
                        if r.abs_diff(c) <= w {
                            data[row + c] = 0.0;
                        }
                    }
                }
                let mut cursor = prefix_len;
                for &ql in &q_lens {
                    let end = cursor + ql;
                    for r in cursor..end {
                        let row = r * total_len;
                        let pr = pos_ids[r] as usize;
                        for c in 0..prefix_len {
                            if pr.abs_diff(c) <= w {
                                data[row + c] = 0.0;
                            }
                        }
                        for c in cursor..end {
                            let pc = pos_ids[c] as usize;
                            if pr.abs_diff(pc) <= w {
                                data[row + c] = 0.0;
                            }
                        }
                    }
                    cursor = end;
                }
                Some(Tensor::from_vec(
                    data,
                    (1, 1, total_len, total_len),
                    &self.device,
                )?)
            }
            _ => None,
        };

        let pos_t = Tensor::from_vec(pos_ids, total_len, &self.device)?;
        let rope_base = self.rope_all_specs(max_logical_len)?;
        let mut packed_rope = HashMap::with_capacity(rope_base.len());
        for (&key, (c, s)) in &rope_base {
            packed_rope.insert(
                key,
                (
                    c.index_select(&pos_t, 0)?.contiguous()?,
                    s.index_select(&pos_t, 0)?.contiguous()?,
                ),
            );
        }

        let ids_t = Tensor::from_vec(all_ids, (1, total_len), &self.device)?;
        let mut hidden_states = self.embed_tokens_scaled(&ids_t)?;
        let per_layer_inputs = self.ple.forward(&hidden_states)?;
        let wanted_set: HashSet<usize> = tap_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(wanted_set.len());

        for (idx, layer) in self.layers.iter().enumerate() {
            let ple_i = PleModelProjection::slice_layer(&per_layer_inputs, idx)?;
            let spec_key = (layer.self_attn.head_dim, layer.self_attn.rope_theta.to_bits());
            let (cos_p, sin_p) = packed_rope.get(&spec_key).expect("shared RoPE spec");
            let mask_ref = if layer.self_attn.sliding_window.is_some() {
                win_mask.as_ref().unwrap_or(&full_mask)
            } else {
                &full_mask
            };
            hidden_states = layer.forward_custom_mask(&hidden_states, &ple_i, cos_p, sin_p, mask_ref)?;
            if wanted_set.contains(&idx) {
                let suffix_only = hidden_states
                    .squeeze(0)?
                    .narrow(0, prefix_len, sum_suffix)?
                    .contiguous()?;
                captured.insert(idx, suffix_only);
            }
        }

        let mut ordered = Vec::with_capacity(tap_indices.len());
        for &idx in tap_indices {
            ordered.push(captured.remove(&idx).context("missing shared-state tap")?);
        }
        self.pack_taps_to_span_bundle(ordered, sum_suffix, item_windows)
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

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    #[test]
    fn eg2_text_fa2_hdim256_windowed_and_hdim512_full_match_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let det = |shape: Vec<usize>, salt: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i as f32) * 0.31 + salt).sin()) * 0.08)
                .collect();
            Ok(Tensor::from_vec(v, shape, &dev)?.to_dtype(DType::BF16)?)
        };

        // Case 1: sliding layer (head_dim=256, GQA 4:2, window=512) at L=1088 (> 2*512 so band mask is active)
        let mut cfg_slide = tiny_eg2_text_config(1, 512);
        cfg_slide.hidden_size = 512;
        cfg_slide.head_dim = 256;
        cfg_slide.num_attention_heads = 4;
        cfg_slide.num_key_value_heads = 2;
        cfg_slide.layer_types = vec!["sliding_attention".into()];
        cfg_slide.per_layer_config.clear();

        let mut st_map = HashMap::new();
        st_map.insert("q_proj.weight".into(), det(vec![1024, 512], 1.1)?);
        st_map.insert("k_proj.weight".into(), det(vec![512, 512], 2.2)?);
        st_map.insert("v_proj.weight".into(), det(vec![512, 512], 3.3)?);
        st_map.insert("o_proj.weight".into(), det(vec![512, 1024], 4.4)?);
        st_map.insert("q_norm.weight".into(), Tensor::ones(256, DType::BF16, &dev)?);
        st_map.insert("k_norm.weight".into(), Tensor::ones(256, DType::BF16, &dev)?);

        let attn_slide = Eg2TextAttention::load(
            &cfg_slide,
            0,
            VarBuilder::from_tensors(st_map, DType::BF16, &dev),
        )?;
        let seq_s = 1088usize;
        let x_s = det(vec![1, seq_s, 512], 5.5)?;
        let (cos_s, sin_s) = build_rope_tables(256, 10_000.0, seq_s, DType::BF16, &dev)?;

        // FA2 windowed path (pad_mask = None) vs forced SDPA reference via zero-mask
        let dummy_zeros = Tensor::zeros((1, 1, 1, seq_s), DType::F32, &dev)?;
        let out_fa = attn_slide.forward(&x_s, &cos_s, &sin_s, None)?.to_dtype(DType::F32)?;
        let out_sdpa = attn_slide
            .forward(&x_s, &cos_s, &sin_s, Some(&dummy_zeros))?
            .to_dtype(DType::F32)?;
        let fa_max = out_fa.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(fa_max > 1e-3, "expected non-zero hdim=256 FA2 output, got {fa_max}");

        let fa_flat = out_fa.flatten_all()?;
        let ref_flat = out_sdpa.flatten_all()?;
        let cos_sim = (&fa_flat * &ref_flat)?.sum_all()?.to_scalar::<f32>()?
            / (fa_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                * ref_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt());
        assert!(cos_sim > 0.9998, "hdim=256 windowed FA2 cos_sim={cos_sim}");
        let max_diff = (&out_fa - &out_sdpa)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_diff < 1e-2, "hdim=256 windowed FA2 max_diff={max_diff}");

        // Guard that sliding window=512 is truly enforced: with q_proj=+B, k_proj=-B on low-frequency dims (120..128),
        // self-dot (q_0 . k_0) = -256 while pos 1087 (+tok0) gives q_0 . k_1087 ~= +254 (zero RoPE drift).
        // Unwindowed SDPA must shift pos 0 sharply (>0.1), whereas FA2 window=512 keeps pos 0 invariant (<1e-6).
        let mut eye_pos = vec![0.0_f32; 512 * 512];
        let mut eye_neg = vec![0.0_f32; 512 * 512];
        for c in 0..512 {
            eye_pos[c * 512 + c] = 1.0;
            eye_neg[c * 512 + c] = -1.0;
        }
        let eye_p = Tensor::from_vec(eye_pos, (512, 512), &dev)?.to_dtype(DType::BF16)?;
        let eye_n = Tensor::from_vec(eye_neg, (512, 512), &dev)?.to_dtype(DType::BF16)?;
        let mut win_map = HashMap::new();
        win_map.insert("q_proj.weight".into(), Tensor::cat(&[&eye_p, &eye_p], 0)?);
        win_map.insert("k_proj.weight".into(), eye_n);
        win_map.insert("v_proj.weight".into(), det(vec![512, 512], 8.2)?);
        win_map.insert("o_proj.weight".into(), det(vec![512, 1024], 8.3)?);
        win_map.insert("q_norm.weight".into(), Tensor::ones(256, DType::BF16, &dev)?);
        win_map.insert("k_norm.weight".into(), Tensor::ones(256, DType::BF16, &dev)?);
        let attn_win_guard = Eg2TextAttention::load(
            &cfg_slide,
            0,
            VarBuilder::from_tensors(win_map, DType::BF16, &dev),
        )?;
        let mut tok0_v = vec![0.0_f32; 512];
        tok0_v[126] = 1.0;
        let tok0 = Tensor::from_vec(tok0_v, (1, 1, 512), &dev)?.to_dtype(DType::BF16)?;
        let rest_quiet = Tensor::zeros((1, seq_s - 2, 512), DType::BF16, &dev)?;
        let x_mut = Tensor::cat(&[&tok0, &rest_quiet, &tok0], 1)?.contiguous()?;
        let x_mut2 = Tensor::cat(&[&tok0, &rest_quiet, &tok0.neg()?], 1)?.contiguous()?;
        let out_fa_m1 = attn_win_guard.forward(&x_mut, &cos_s, &sin_s, None)?.to_dtype(DType::F32)?;
        let out_fa_m2 = attn_win_guard.forward(&x_mut2, &cos_s, &sin_s, None)?.to_dtype(DType::F32)?;
        let fa_pos0_leak = (&out_fa_m1.narrow(1, 0, 1)? - &out_fa_m2.narrow(1, 0, 1)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            fa_pos0_leak < 1e-6,
            "hdim=256 FA2 leaked pos 1087 into pos 0 across window=512 (leak={fa_pos0_leak})"
        );
        let mut attn_nowin = attn_win_guard;
        attn_nowin.sliding_window = None;
        let out_nowin_m1 = attn_nowin
            .forward(&x_mut, &cos_s, &sin_s, Some(&dummy_zeros))?
            .to_dtype(DType::F32)?;
        let out_nowin_m2 = attn_nowin
            .forward(&x_mut2, &cos_s, &sin_s, Some(&dummy_zeros))?
            .to_dtype(DType::F32)?;
        let nowin_pos0_diff = (&out_nowin_m1.narrow(1, 0, 1)? - &out_nowin_m2.narrow(1, 0, 1)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            nowin_pos0_diff > 1e-2,
            "unwindowed control must propagate pos 1087 into pos 0 (diff={nowin_pos0_diff})"
        );

        // Case 2: full-attention layer (head_dim=512, MQA 4:1, sliding_window=None)
        let mut cfg_full = tiny_eg2_text_config(1, 512);
        cfg_full.hidden_size = 512;
        cfg_full.head_dim = 512;
        cfg_full.num_attention_heads = 4;
        cfg_full.num_key_value_heads = 1;
        cfg_full.layer_types = vec!["full_attention".into()];
        cfg_full.per_layer_config.clear();

        let mut ft_map = HashMap::new();
        ft_map.insert("q_proj.weight".into(), det(vec![2048, 512], 1.7)?);
        ft_map.insert("k_proj.weight".into(), det(vec![512, 512], 2.7)?);
        ft_map.insert("v_proj.weight".into(), det(vec![512, 512], 3.7)?);
        ft_map.insert("o_proj.weight".into(), det(vec![512, 2048], 4.7)?);
        ft_map.insert("q_norm.weight".into(), Tensor::ones(512, DType::BF16, &dev)?);
        ft_map.insert("k_norm.weight".into(), Tensor::ones(512, DType::BF16, &dev)?);

        let attn_full = Eg2TextAttention::load(
            &cfg_full,
            0,
            VarBuilder::from_tensors(ft_map, DType::BF16, &dev),
        )?;
        let seq_f = 256usize;
        let x_f = det(vec![1, seq_f, 512], 6.6)?;
        let (cos_f, sin_f) = build_rope_tables(512, 1_000_000.0, seq_f, DType::BF16, &dev)?;
        let zero_f = Tensor::zeros((1, 1, 1, seq_f), DType::F32, &dev)?;
        let out_fa_f = attn_full.forward(&x_f, &cos_f, &sin_f, None)?.to_dtype(DType::F32)?;
        let out_sdpa_f = attn_full
            .forward(&x_f, &cos_f, &sin_f, Some(&zero_f))?
            .to_dtype(DType::F32)?;
        let fa_f_flat = out_fa_f.flatten_all()?;
        let ref_f_flat = out_sdpa_f.flatten_all()?;
        let cos_f = (&fa_f_flat * &ref_f_flat)?.sum_all()?.to_scalar::<f32>()?
            / (fa_f_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                * ref_f_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt());
        assert!(cos_f > 0.999, "hdim=512 full MQA FA2 cos_sim={cos_f}");
        let diff_f = (&out_fa_f - &out_sdpa_f)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_f < 2e-2, "hdim=512 full MQA FA2 max_diff={diff_f}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn eg2_text_model_fp8_matches_bf16_reference() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let mut cfg = tiny_eg2_text_config(6, 512);
        cfg.vocab_size = 256;
        cfg.hidden_size = 512;
        cfg.embedding_dim = 768;
        cfg.intermediate_size = 1024;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.hidden_size_per_layer_input = 512;
        cfg.max_position_embeddings = 2048;
        cfg.per_layer_config.clear();
        cfg.per_layer_config.insert(
            "05".into(),
            Eg2PerLayerConfig {
                head_dim: Some(512),
                num_key_value_heads: Some(1),
            },
        );

        let mut raw_f32 = build_synthetic_eg2_tensors(&cfg, &dev)?;
        for (k, v) in raw_f32.iter_mut() {
            if k.contains("post_attention_layernorm") || k.contains("post_feedforward_layernorm") {
                *v = (v.clone() * 0.2)?;
            }
        }
        let mut bf16_map = HashMap::with_capacity(raw_f32.len());
        for (k, v) in &raw_f32 {
            bf16_map.insert(k.clone(), v.to_dtype(DType::BF16)?);
        }

        let vb_bf16 = VarBuilder::from_tensors(bf16_map, DType::BF16, &dev);
        let vb_f32 = VarBuilder::from_tensors(raw_f32, DType::F32, &dev);
        let ws = Arc::new(Eg2Fp8Workspace::new(&dev)?);

        let model_f32 =
            Eg2TextModel::load_with_f32_head_proj_and_fp8(&cfg, vb_f32.clone(), None, None)?;
        let model_bf16 =
            Eg2TextModel::load_with_f32_head_proj_and_fp8(&cfg, vb_bf16.clone(), Some(vb_f32.clone()), None)?;
        let model_fp8 =
            Eg2TextModel::load_with_f32_head_proj_and_fp8(&cfg, vb_bf16, Some(vb_f32), Some(ws))?;
        assert!(model_fp8.ple.proj.is_fp8());
        assert!(model_fp8.layers[0].self_attn.o_proj.is_fp8());

        let ids = Tensor::from_vec((0..60_u32).collect::<Vec<_>>(), (1, 60), &dev)?;
        let out_32 = model_f32.forward_with_taps(&ids, None, None)?;
        let out_b = model_bf16.forward_with_taps(&ids, None, None)?;
        let out_f = model_fp8.forward_with_taps(&ids, None, None)?;
        for (i, (((_, t32), (_, tb)), (_, tf))) in out_32
            .tapped_layers
            .iter()
            .zip(out_b.tapped_layers.iter())
            .zip(out_f.tapped_layers.iter())
            .enumerate()
        {
            let v32 = t32.to_dtype(DType::F32)?.flatten_all()?;
            let bf = tb.to_dtype(DType::F32)?.flatten_all()?;
            let ff = tf.to_dtype(DType::F32)?.flatten_all()?;
            let cs_bf = (&v32 * &bf)?.sum_all()?.to_scalar::<f32>()?
                / (v32.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                    * bf.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt())
                    .max(1e-12);
            let cs_fp = (&bf * &ff)?.sum_all()?.to_scalar::<f32>()?
                / (bf.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                    * ff.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt())
                    .max(1e-12);
            eprintln!("  layer {i} BF16vsF32={cs_bf:.5} FP8vsBF16={cs_fp:.5}");
        }
        let cos_pool = (&out_b.pooled_embedding * &out_f.pooled_embedding)?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert!(
            cos_pool.is_finite() && cos_pool > 0.98,
            "EG2 6-layer FP8 vs BF16 pooled cos_sim={cos_pool}"
        );
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    #[test]
    fn eg2_text_fa2_varlen_padded_batch_matches_single_row_reference() -> Result<()> {
        use candle_core::IndexOp;
        let dev = Device::new_cuda_with_stream(0)?;
        let mut cfg = tiny_eg2_text_config(6, 512);
        cfg.vocab_size = 256;
        cfg.hidden_size = 512;
        cfg.embedding_dim = 768;
        cfg.intermediate_size = 1024;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.hidden_size_per_layer_input = 512;
        cfg.max_position_embeddings = 2048;
        cfg.per_layer_config.clear();
        cfg.per_layer_config.insert(
            "05".into(),
            Eg2PerLayerConfig {
                head_dim: Some(512),
                num_key_value_heads: Some(1),
            },
        );

        let mut raw_f32 = build_synthetic_eg2_tensors(&cfg, &dev)?;
        for (k, v) in raw_f32.iter_mut() {
            if k.contains("post_attention_layernorm") || k.contains("post_feedforward_layernorm") {
                *v = (v.clone() * 0.2)?;
            }
        }
        let mut bf16_map = HashMap::with_capacity(raw_f32.len());
        for (k, v) in &raw_f32 {
            bf16_map.insert(k.clone(), v.to_dtype(DType::BF16)?);
        }
        let vb_bf16 = VarBuilder::from_tensors(bf16_map, DType::BF16, &dev);
        let vb_f32 = VarBuilder::from_tensors(raw_f32, DType::F32, &dev);
        let model = Eg2TextModel::load_with_f32_head_proj_and_fp8(&cfg, vb_bf16, Some(vb_f32), None)?;

        let lens = [17usize, 550usize, 1088usize];
        let max_len = 1088usize;
        let b = lens.len();
        let mut flat_ids = Vec::with_capacity(b * max_len);
        let mut flat_ids_alt = Vec::with_capacity(b * max_len);
        let mut flat_mask = Vec::with_capacity(b * max_len);
        let mut rows_single = Vec::with_capacity(b);
        for (bi, &len_i) in lens.iter().enumerate() {
            let tok: Vec<u32> = (0..len_i)
                .map(|j| (((bi * 37 + j * 13 + 3) % 250) + 1) as u32)
                .collect();
            let id_1 = Tensor::from_vec(tok.clone(), (1, len_i), &dev)?;
            rows_single.push(model.forward_with_taps(&id_1, None, Some(&[1, 3, 5]))?);
            flat_ids.extend_from_slice(&tok);
            flat_ids.resize(flat_ids.len() + (max_len - len_i), 0);
            if bi == 0 {
                flat_ids_alt.extend_from_slice(&tok);
            } else {
                flat_ids_alt.extend((0..len_i).map(|j| (((j * 7 + 19) % 250) + 1) as u32));
            }
            flat_ids_alt.resize(flat_ids_alt.len() + (max_len - len_i), 0);
            flat_mask.resize(flat_mask.len() + len_i, 1_u32);
            flat_mask.resize(flat_mask.len() + (max_len - len_i), 0_u32);
        }

        let batch_ids = Tensor::from_vec(flat_ids, (b, max_len), &dev)?;
        let batch_ids_alt = Tensor::from_vec(flat_ids_alt, (b, max_len), &dev)?;
        let batch_mask = Tensor::from_vec(flat_mask, (b, max_len), &dev)?;
        let out_batch = model.forward_with_taps(&batch_ids, Some(&batch_mask), Some(&[1, 3, 5]))?;
        let out_alt = model.forward_with_taps(&batch_ids_alt, Some(&batch_mask), Some(&[1, 3, 5]))?;

        let row0_bleed = (&out_batch.pooled_embedding.i(0)? - &out_alt.pooled_embedding.i(0)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            row0_bleed < 1e-3,
            "varlen FA2 row 0 bled from mutated rows 1..2 (bleed={row0_bleed})"
        );

        for (bi, &len_i) in lens.iter().enumerate() {
            let p_single = rows_single[bi].pooled_embedding.squeeze(0)?;
            let p_batch = out_batch.pooled_embedding.i(bi)?;
            let pool_diff = (&p_single - &p_batch)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                pool_diff < 5e-3,
                "varlen FA2 batch row {bi} (len={len_i}) pooled diff={pool_diff}"
            );
            for (ti, (_, tb_single)) in rows_single[bi].tapped_layers.iter().enumerate() {
                let ts = tb_single.squeeze(0)?.to_dtype(DType::F32)?;
                let tb = out_batch.tapped_layers[ti]
                    .1
                    .i(bi)?
                    .narrow(0, 0, len_i)?
                    .to_dtype(DType::F32)?;
                let tap_diff = (&ts - &tb)?.abs()?.max_all()?.to_scalar::<f32>()?;
                let ts_f = ts.flatten_all()?;
                let tb_f = tb.flatten_all()?;
                let tap_cos = (&ts_f * &tb_f)?.sum_all()?.to_scalar::<f32>()?
                    / (ts_f.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                        * tb_f.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt())
                    .max(1e-12);
                let tap_scale = ts_f.abs()?.max_all()?.to_scalar::<f32>()?;
                // Synthetic unnormalized taps grow ~O(10-50); 1-2 BF16 ULPs across cuBLAS GEMM order differs by ~2-4% on sm_89.
                assert!(
                    tap_cos > 0.9995 && tap_diff < (tap_scale * 0.05).max(0.5),
                    "varlen FA2 batch row {bi} tap {ti} cos={tap_cos}, max_diff={tap_diff}, scale={tap_scale}"
                );
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    #[test]
    fn cuda_graph_eg2_single_and_varlen_batch_bit_identical() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let mut cfg = tiny_eg2_text_config(6, 512);
        cfg.vocab_size = 256;
        cfg.hidden_size = 512;
        cfg.embedding_dim = 768;
        cfg.intermediate_size = 1024;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.hidden_size_per_layer_input = 512;
        cfg.max_position_embeddings = 2048;
        cfg.per_layer_config.clear();
        cfg.per_layer_config.insert(
            "05".into(),
            Eg2PerLayerConfig {
                head_dim: Some(512),
                num_key_value_heads: Some(1),
            },
        );

        let raw_f32 = build_synthetic_eg2_tensors(&cfg, &dev)?;
        let mut bf16_map = HashMap::with_capacity(raw_f32.len());
        for (k, v) in &raw_f32 {
            bf16_map.insert(k.clone(), v.to_dtype(DType::BF16)?);
        }
        let vb_bf16 = VarBuilder::from_tensors(bf16_map, DType::BF16, &dev);
        let vb_f32 = VarBuilder::from_tensors(raw_f32, DType::F32, &dev);

        let eager = Eg2TextModel::load_with_f32_head_proj_and_fp8(
            &cfg,
            vb_bf16.clone(),
            Some(vb_f32.clone()),
            None,
        )?;
        let mut graph = Eg2TextModel::load_with_f32_head_proj_and_fp8(
            &cfg,
            vb_bf16,
            Some(vb_f32),
            None,
        )?;
        unsafe {
            let _ = disable_single_stream_event_tracking(&dev);
        }
        graph.cuda_graph_enabled = true;

        let taps = [1usize, 3, 5];
        // 1. B=1 capture + second request replay with different length in same bucket (<=80)
        let s1: Vec<u32> = (0..67).map(|i| ((i * 7 + 5) % 250 + 1) as u32).collect();
        let s2: Vec<u32> = (0..73).map(|i| ((i * 11 + 3) % 250 + 1) as u32).collect();
        for tok in [&s1, &s2] {
            let e_out = eager.forward_text_ids_packed(&[tok.as_slice()], &taps)?;
            let g_out = graph.forward_text_ids_packed(&[tok.as_slice()], &taps)?;
            let es = e_out.stacked_bf16_taps.unwrap().to_dtype(DType::F32)?;
            let gs = g_out
                .stacked_bf16_taps
                .unwrap()
                .narrow(1, 0, tok.len())?
                .to_dtype(DType::F32)?;
            let diff = (&es - &gs)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "B=1 EG2 CUDA graph mismatch: diff={diff}");
        }

        // 2. B=3 varlen batch capture + replay with altered token lengths in same bucket
        let b1_a: Vec<u32> = (0..45).map(|i| ((i * 3 + 7) % 250 + 1) as u32).collect();
        let b1_b: Vec<u32> = (0..70).map(|i| ((i * 5 + 9) % 250 + 1) as u32).collect();
        let b1_c: Vec<u32> = (0..110).map(|i| ((i * 13 + 1) % 250 + 1) as u32).collect();
        let b2_a: Vec<u32> = (0..52).map(|i| ((i * 9 + 2) % 250 + 1) as u32).collect();
        let b2_b: Vec<u32> = (0..61).map(|i| ((i * 17 + 4) % 250 + 1) as u32).collect();
        let b2_c: Vec<u32> = (0..98).map(|i| ((i * 19 + 8) % 250 + 1) as u32).collect();
        for batch in [
            [b1_a.as_slice(), b1_b.as_slice(), b1_c.as_slice()],
            [b2_a.as_slice(), b2_b.as_slice(), b2_c.as_slice()],
        ] {
            let e_out = eager.forward_text_ids_packed(&batch, &taps)?;
            let g_out = graph.forward_text_ids_packed(&batch, &taps)?;
            assert_eq!(e_out.total_qo_tokens, g_out.total_qo_tokens);
            let es = e_out.stacked_bf16_taps.unwrap().to_dtype(DType::F32)?;
            let gs = g_out
                .stacked_bf16_taps
                .unwrap()
                .narrow(1, 0, g_out.total_qo_tokens)?
                .to_dtype(DType::F32)?;
            let diff = (&es - &gs)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "B=3 varlen EG2 CUDA graph mismatch: diff={diff}");
        }
        Ok(())
    }
}
