//! `gemma4_audio` Conformer encoder (`305.61M`, 12L, H=1024, chunked local-left relative attn,
//! Macaron dual SiLU FFNs, causal depthwise lconv1d, `ClippedLinear`) + `embed_audio` (`1536 -> 512`)
//! for `HerbEmbeddingGemma2` (`HER-16` M4b).
//!
//! Matches `transformers==5.24.1` `Gemma4AudioModel` and `EmbeddingGemma2MultimodalEmbedder`:
//! - `Eg2AudioSubsampleConvProjection`: 2x (`3x3` stride `2` pad `1` Conv2d -> biasless `LayerNorm` -> `ReLU`)
//!   reducing `[B, T_mel, 128]` -> `[B, T_sub, 32, 32]` -> linear `[1024, 1024]`, plus `mask[:, ::2]` propagation.
//! - `Eg2AudioRelPositionalEncoding`: fixed `[sin..., cos...]` over `[context_size//2 ..= 0]` (`[1, 13, 1024]`).
//! - `Eg2AudioAttention`: `ClippedLinear` Q/K/V/post, `q_scale = d^-0.5 / ln(2) * softplus(per_dim_scale)`,
//!   `k_scale = ln(1+e) / ln(2)`, chunked context (`chunk=12, left=13, right=0 => context=24`), `_rel_shift`,
//!   `tanh(scores / 50.0) * 50.0` softcap, 5D blocked valid+window mask (`-1e9`).
//! - `Eg2AudioFeedForward` (Macaron `residual_weight=0.5`, `gradient_clipping=1e10`, SiLU) &
//!   `Eg2AudioLightConv1d` (`linear_start` -> GLU -> causal `kernel=5` 5-tap depthwise conv -> `conv_norm` -> SiLU -> `linear_end`).
//! - `output_proj` (`1024 -> 1536` w/ bias) + `embed_audio` (`rms_norm_unscaled` -> `[512, 1536]` linear).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{ops, Linear, Module, VarBuilder};
use std::path::Path;
use std::sync::Arc;

use crate::config::Eg2AudioConfig;
use crate::model::eg2_text::{rms_norm_unscaled, Eg2RmsNorm};
use crate::model::quant::{Eg2Fp8Workspace, Eg2Linear};

fn apply_clamp_bounds(x: &Tensor, min_val: f64, max_val: f64) -> Result<Tensor> {
    let min_fin = min_val.is_finite();
    let max_fin = max_val.is_finite();
    if min_fin && max_fin {
        return Ok(x.clamp(min_val, max_val)?);
    }
    let mut out = x.clone();
    if min_fin {
        let lo = Tensor::full(min_val as f32, (), x.device())?
            .to_dtype(x.dtype())?
            .broadcast_as(x.shape())?;
        out = out.maximum(&lo)?;
    }
    if max_fin {
        let hi = Tensor::full(max_val as f32, (), x.device())?
            .to_dtype(x.dtype())?
            .broadcast_as(x.shape())?;
        out = out.minimum(&hi)?;
    }
    Ok(out)
}

fn load_scalar_bound(vb: &VarBuilder, name: &str) -> Result<f64> {
    let t = if vb.contains_tensor(name) {
        vb.get((), name)
            .with_context(|| format!("loading scalar bound {name}"))?
    } else {
        bail!("missing expected ClippableLinear bound tensor {name}");
    };
    Ok(t.to_dtype(DType::F32)?.to_scalar::<f32>()? as f64)
}

/// Biasless `torch.nn.LayerNorm(dim, eps, elementwise_affine=True, bias=False)` computed in FP32.
fn layer_norm_no_bias(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let mean = x32.mean_keepdim(D::Minus1)?;
    let centered = x32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_std = (var + eps)?.powf(-0.5)?;
    let w32 = weight.to_dtype(DType::F32)?;
    Ok(centered
        .broadcast_mul(&inv_std)?
        .broadcast_mul(&w32)?
        .to_dtype(orig_dtype)?)
}

fn glu_last_dim(x: &Tensor) -> Result<Tensor> {
    let last = x.dim(D::Minus1)?;
    if last % 2 != 0 {
        bail!("GLU requires even last dimension, got {last}");
    }
    let half = last / 2;
    let a = x.narrow(D::Minus1, 0, half)?;
    let b = x.narrow(D::Minus1, half, half)?;
    Ok((a * ops::sigmoid(&b)?)?)
}

/// `Gemma4ClippableLinear` supporting optional checkpoint `input_{min,max}` / `output_{min,max}` clamps.
#[derive(Debug, Clone)]
pub struct Eg2ClippedLinear {
    pub linear: Eg2Linear,
    pub use_clipped: bool,
    pub input_min: f64,
    pub input_max: f64,
    pub output_min: f64,
    pub output_max: f64,
}

impl Eg2ClippedLinear {
    pub fn load(in_dim: usize, out_dim: usize, use_clipped: bool, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(in_dim, out_dim, use_clipped, vb, None)
    }

    pub fn load_with_fp8(
        in_dim: usize,
        out_dim: usize,
        use_clipped: bool,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let lin = Eg2Linear::load_no_bias(in_dim, out_dim, vb.pp("linear"), workspace)
            .context("loading Gemma4ClippableLinear .linear")?;
        let (input_min, input_max, output_min, output_max) = if use_clipped {
            (
                load_scalar_bound(&vb, "input_min")?,
                load_scalar_bound(&vb, "input_max")?,
                load_scalar_bound(&vb, "output_min")?,
                load_scalar_bound(&vb, "output_max")?,
            )
        } else {
            (
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
            )
        };
        Ok(Self {
            linear: lin,
            use_clipped,
            input_min,
            input_max,
            output_min,
            output_max,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = if self.use_clipped {
            apply_clamp_bounds(x, self.input_min, self.input_max)?
        } else {
            x.clone()
        };
        let y = self.linear.forward(&h)?;
        if self.use_clipped {
            apply_clamp_bounds(&y, self.output_min, self.output_max)
        } else {
            Ok(y)
        }
    }
}

#[derive(Debug, Clone)]
pub struct Eg2AudioSubsampleLayer {
    pub conv_weight: Tensor,
    pub norm_weight: Tensor,
    pub eps: f64,
}

impl Eg2AudioSubsampleLayer {
    pub fn load(in_ch: usize, out_ch: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let conv_weight = vb
            .get((out_ch, in_ch, 3, 3), "conv.weight")
            .context("loading audio subsample conv.weight")?
            .contiguous()?;
        let norm_weight = vb
            .get(out_ch, "norm.weight")
            .context("loading audio subsample norm.weight")?
            .contiguous()?;
        Ok(Self {
            conv_weight,
            norm_weight,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor, mask: Option<&[Vec<bool>]>) -> Result<(Tensor, Option<Vec<Vec<bool>>>)> {
        let (b, _c, t, _f) = x.dims4()?;
        let mut hidden = x.clone();
        if let Some(m_rows) = mask {
            if m_rows.len() != b {
                bail!("Subsample mask batch {} != tensor batch {b}", m_rows.len());
            }
            let mut m_flat = Vec::with_capacity(b * t);
            for row in m_rows {
                if row.len() != t {
                    bail!("Subsample mask time len {} != tensor T={t}", row.len());
                }
                for &v in row {
                    m_flat.push(if v { 1.0_f32 } else { 0.0_f32 });
                }
            }
            let m_t = Tensor::from_vec(m_flat, (b, 1, t, 1), hidden.device())?
                .to_dtype(hidden.dtype())?;
            hidden = hidden.broadcast_mul(&m_t)?;
        }

        let conv_in = hidden.to_dtype(self.conv_weight.dtype())?;
        // Candle CPU conv2d uses tiled GEMM that rejects BF16; run tiny subsample conv in FP32 on CPU.
        let hidden = if conv_in.device().is_cpu() && conv_in.dtype() == DType::BF16 {
            conv_in
                .to_dtype(DType::F32)?
                .conv2d(&self.conv_weight.to_dtype(DType::F32)?, 1, 2, 1, 1)?
                .to_dtype(self.conv_weight.dtype())?
        } else {
            conv_in.conv2d(&self.conv_weight, 1, 2, 1, 1)?
        };
        let nchw_normed = layer_norm_no_bias(
            &hidden.permute((0, 2, 3, 1))?.contiguous()?,
            &self.norm_weight,
            self.eps,
        )?
        .relu()?
        .permute((0, 3, 1, 2))?
        .contiguous()?;

        let next_mask = mask.map(|rows| {
            rows.iter()
                .map(|row| row.iter().step_by(2).copied().collect())
                .collect()
        });
        Ok((nchw_normed, next_mask))
    }
}

/// `Gemma4AudioSubSampleConvProjection` (`audio_tower.subsample_conv_projection.*`).
#[derive(Debug, Clone)]
pub struct Eg2AudioSubsampleProjection {
    pub layer0: Eg2AudioSubsampleLayer,
    pub layer1: Eg2AudioSubsampleLayer,
    pub input_proj_linear: Eg2Linear,
}

impl Eg2AudioSubsampleProjection {
    pub fn load(cfg: &Eg2AudioConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2AudioConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let ch = if cfg.subsampling_conv_channels.len() >= 2 {
            (cfg.subsampling_conv_channels[0], cfg.subsampling_conv_channels[1])
        } else {
            (128, 32)
        };
        let layer0 = Eg2AudioSubsampleLayer::load(1, ch.0, cfg.rms_norm_eps, vb.pp("layer0"))?;
        let layer1 = Eg2AudioSubsampleLayer::load(ch.0, ch.1, cfg.rms_norm_eps, vb.pp("layer1"))?;
        let proj_in_dim = (ch.0 / 4) * ch.1;
        let input_proj_linear = Eg2Linear::load_no_bias(
            proj_in_dim,
            cfg.hidden_size,
            vb.pp("input_proj_linear"),
            workspace,
        )
        .context("loading subsample_conv_projection.input_proj_linear")?;
        Ok(Self {
            layer0,
            layer1,
            input_proj_linear,
        })
    }

    pub fn forward(
        &self,
        input_features: &Tensor,
        input_features_mask: Option<&[Vec<bool>]>,
    ) -> Result<(Tensor, Option<Vec<Vec<bool>>>)> {
        let (b, t, f) = input_features
            .dims3()
            .context("input_features must be [B, T_mel, F]")?;
        let hidden = input_features.unsqueeze(1)?; // [B, 1, T, F]
        let (h0, m0) = self.layer0.forward(&hidden, input_features_mask)?;
        let (h1, m1) = self.layer1.forward(&h0, m0.as_deref())?;
        let (b1, _c1, t_out, _w_out) = h1.dims4()?;
        if b1 != b {
            bail!("Unexpected batch size after subsampling conv: {b1} vs {b} (T={t}, F={f})");
        }
        let flat = h1.permute((0, 2, 3, 1))?.contiguous()?.reshape((b, t_out, ()))?;
        let projected = self.input_proj_linear.forward(&flat)?;
        Ok((projected, m1))
    }
}

/// Exact port of `Gemma4AudioRelPositionalEncoding` producing `[1, context_size / 2 + 1, hidden_size]`.
pub fn build_audio_rel_pos_embeddings(
    cfg: &Eg2AudioConfig,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let max_past_horizon = cfg.attention_context_left.saturating_sub(1);
    let context_size = cfg.attention_chunk_size + max_past_horizon + cfg.attention_context_right;
    let max_pos = (context_size / 2) as isize;
    let pos_len = (max_pos + 1) as usize;
    let half = cfg.hidden_size / 2;
    let denom = half.saturating_sub(1).max(1) as f64;
    let log_inc = (10000.0_f64).ln() / denom;

    let inv_timescales: Vec<f64> = (0..half)
        .map(|k| (-(k as f64) * log_inc).exp())
        .collect();
    let mut out = vec![0.0_f32; pos_len * cfg.hidden_size];
    for (pi, p) in (0..=max_pos).rev().enumerate() {
        let row = pi * cfg.hidden_size;
        for (i, &inv_t) in inv_timescales.iter().enumerate() {
            let ang = (p as f64) * inv_t;
            out[row + i] = ang.sin() as f32;
            out[row + half + i] = ang.cos() as f32;
        }
    }
    Ok(Tensor::from_vec(out, (1, pos_len, cfg.hidden_size), device)?.to_dtype(dtype)?)
}

/// Build the 5D blocked attention allowance mask `[B, 1, num_blocks, chunk_size, context_size]`
/// (`1u8` = allowed, `0u8` = masked with `attention_invalid_logits_value`) matching
/// `Gemma4AudioModel._convert_4d_mask_to_blocked_5d(create_bidirectional_mask(..., sliding_window_mask_function))`.
pub fn build_audio_blocked_allowed_mask(
    batch_size: usize,
    seq_len: usize,
    cfg: &Eg2AudioConfig,
    output_mask: Option<&[Vec<bool>]>,
    device: &Device,
) -> Result<Tensor> {
    let chunk_size = cfg.attention_chunk_size;
    let max_past_horizon = cfg.attention_context_left.saturating_sub(1);
    let max_future_horizon = cfg.attention_context_right;
    let context_size = chunk_size + max_past_horizon + max_future_horizon;
    let num_blocks = seq_len.div_ceil(chunk_size).max(1);

    if let Some(m_rows) = output_mask {
        if m_rows.len() != batch_size {
            bail!(
                "Audio output_mask batch {} != batch_size={batch_size}",
                m_rows.len()
            );
        }
        for (bi, row) in m_rows.iter().enumerate() {
            if row.len() != seq_len {
                bail!(
                    "Audio output_mask[{bi}] len {} != seq_len={seq_len}",
                    row.len()
                );
            }
        }
    }

    let left_win = max_past_horizon as isize;
    let right_win = max_future_horizon as isize;
    let past_isize = max_past_horizon as isize;
    let mut allowed = vec![0u8; batch_size * num_blocks * chunk_size * context_size];
    for bi in 0..batch_size {
        for blk in 0..num_blocks {
            for qi in 0..chunk_size {
                let q_abs = blk * chunk_size + qi;
                let base_idx =
                    ((bi * num_blocks + blk) * chunk_size + qi) * context_size;
                if q_abs >= seq_len {
                    continue;
                }
                for ci in 0..context_size {
                    let kv_abs_signed = (blk * chunk_size + ci) as isize - past_isize;
                    if kv_abs_signed < 0 || (kv_abs_signed as usize) >= seq_len {
                        continue;
                    }
                    let kv_abs = kv_abs_signed as usize;
                    if let Some(m_rows) = output_mask {
                        if !m_rows[bi][kv_abs] {
                            continue;
                        }
                    }
                    let dist = q_abs as isize - kv_abs_signed;
                    let in_window = (dist >= 0 && dist < left_win)
                        || (dist < 0 && (-dist) < right_win);
                    if in_window {
                        allowed[base_idx + ci] = 1u8;
                    }
                }
            }
        }
    }
    Ok(Tensor::from_vec(
        allowed,
        (batch_size, 1, num_blocks, chunk_size, context_size),
        device,
    )?)
}

#[derive(Debug, Clone)]
pub struct Eg2AudioAttention {
    pub q_proj: Eg2ClippedLinear,
    pub k_proj: Eg2ClippedLinear,
    pub v_proj: Eg2ClippedLinear,
    pub post: Eg2ClippedLinear,
    pub relative_k_proj: Eg2Linear,
    pub q_scale_per_dim: Tensor, // [1, 1, 1, head_dim] F32 = ((head_dim^-0.5)/ln2) * softplus(per_dim_scale)
    pub k_scale: f64,
    pub softcap: f64,
    pub invalid_logits_value: f64,
    pub num_heads: usize,
    pub head_dim: usize,
    pub chunk_size: usize,
    pub max_past_horizon: usize,
    pub max_future_horizon: usize,
    pub context_size: usize,
}

impl Eg2AudioAttention {
    pub fn load(cfg: &Eg2AudioConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2AudioConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.hidden_size / num_heads;
        let proj_dim = num_heads * head_dim;

        let q_proj = Eg2ClippedLinear::load_with_fp8(
            cfg.hidden_size,
            proj_dim,
            cfg.use_clipped_linears,
            vb.pp("q_proj"),
            workspace,
        )?;
        let k_proj = Eg2ClippedLinear::load_with_fp8(
            cfg.hidden_size,
            proj_dim,
            cfg.use_clipped_linears,
            vb.pp("k_proj"),
            workspace,
        )?;
        let v_proj = Eg2ClippedLinear::load_with_fp8(
            cfg.hidden_size,
            proj_dim,
            cfg.use_clipped_linears,
            vb.pp("v_proj"),
            workspace,
        )?;
        let post = Eg2ClippedLinear::load_with_fp8(
            cfg.hidden_size,
            cfg.hidden_size,
            cfg.use_clipped_linears,
            vb.pp("post"),
            workspace,
        )?;
        let relative_k_proj = Eg2Linear::load_no_bias(
            cfg.hidden_size,
            proj_dim,
            vb.pp("relative_k_proj"),
            workspace,
        )
        .context("loading audio self_attn.relative_k_proj")?;

        let per_dim_raw = vb
            .get(head_dim, "per_dim_scale")
            .context("loading audio self_attn.per_dim_scale")?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let q_scale = (head_dim as f64).powf(-0.5) / 2.0_f64.ln();
        let scaled: Vec<f32> = per_dim_raw
            .into_iter()
            .map(|v| {
                let vf = v as f64;
                let sp = if vf > 20.0 {
                    vf
                } else {
                    (1.0 + vf.exp()).ln()
                };
                (q_scale * sp) as f32
            })
            .collect();
        let q_scale_per_dim = Tensor::from_vec(scaled, (1, 1, 1, head_dim), vb.device())?;

        let max_past_horizon = cfg.attention_context_left.saturating_sub(1);
        let max_future_horizon = cfg.attention_context_right;
        let context_size = cfg.attention_chunk_size + max_past_horizon + max_future_horizon;
        let softcap = if cfg.attention_logit_cap > 0.0 {
            cfg.attention_logit_cap
        } else {
            50.0
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            post,
            relative_k_proj,
            q_scale_per_dim,
            k_scale: (1.0 + std::f64::consts::E).ln() / 2.0_f64.ln(),
            softcap,
            invalid_logits_value: cfg.attention_invalid_logits_value,
            num_heads,
            head_dim,
            chunk_size: cfg.attention_chunk_size,
            max_past_horizon,
            max_future_horizon,
            context_size,
        })
    }

    fn convert_to_block(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq_len, h, d) = x.dims4()?;
        let num_blocks = seq_len.div_ceil(self.chunk_size);
        let pad = num_blocks * self.chunk_size - seq_len;
        let padded = if pad > 0 {
            let zeros = Tensor::zeros((b, pad, h, d), x.dtype(), x.device())?;
            Tensor::cat(&[x, &zeros], 1)?
        } else {
            x.clone()
        };
        Ok(padded
            .reshape((b, num_blocks, self.chunk_size, h, d))?
            .contiguous()?)
    }

    fn extract_block_context(&self, x: &Tensor, num_blocks: usize) -> Result<Tensor> {
        let (b, _seq_len, h, d) = x.dims4()?;
        let mut parts = Vec::with_capacity(3);
        if self.max_past_horizon > 0 {
            parts.push(Tensor::zeros(
                (b, self.max_past_horizon, h, d),
                x.dtype(),
                x.device(),
            )?);
        }
        parts.push(x.clone());
        let pad_right = self.max_future_horizon + self.chunk_size.saturating_sub(1);
        if pad_right > 0 {
            parts.push(Tensor::zeros((b, pad_right, h, d), x.dtype(), x.device())?);
        }
        let padded = Tensor::cat(&parts, 1)?;
        let mut windows = Vec::with_capacity(num_blocks);
        for blk in 0..num_blocks {
            windows.push(padded.narrow(1, blk * self.chunk_size, self.context_size)?);
        }
        Ok(Tensor::stack(&windows, 1)?.contiguous()?) // [B, num_blocks, context_size, H, D]
    }

    fn rel_shift(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, num_blocks, block_size, pos_len) = x.dims5()?;
        let pad_cols = self.context_size + 1 - pos_len;
        let padded = if pad_cols > 0 {
            let zeros = Tensor::zeros(
                (b, h, num_blocks, block_size, pad_cols),
                x.dtype(),
                x.device(),
            )?;
            Tensor::cat(&[x, &zeros], 4)?
        } else {
            x.clone()
        };
        let flat = padded.reshape((b, h, num_blocks, block_size * (self.context_size + 1)))?;
        let trimmed = flat.narrow(3, 0, block_size * self.context_size)?;
        Ok(trimmed
            .reshape((b, h, num_blocks, block_size, self.context_size))?
            .contiguous()?)
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        position_embeddings: &Tensor,
        allowed_mask_5d: Option<&Tensor>,
    ) -> Result<Tensor> {
        let orig_dtype = hidden_states.dtype();
        let (b, seq_len, _hidden) = hidden_states.dims3()?;
        if seq_len == 0 {
            return Ok(hidden_states.clone());
        }
        let h = self.num_heads;
        let d = self.head_dim;

        let q = self
            .q_proj
            .forward(hidden_states)?
            .to_dtype(DType::F32)?
            .reshape((b, seq_len, h, d))?
            .broadcast_mul(&self.q_scale_per_dim)?;
        let k = (self
            .k_proj
            .forward(hidden_states)?
            .to_dtype(DType::F32)?
            .reshape((b, seq_len, h, d))?
            * self.k_scale)?;
        let v = self
            .v_proj
            .forward(hidden_states)?
            .to_dtype(DType::F32)?
            .reshape((b, seq_len, h, d))?;

        let q_blk = self.convert_to_block(&q)?; // [B, NB, C, H, D]
        let num_blocks = q_blk.dim(1)?;
        let k_ctx = self.extract_block_context(&k, num_blocks)?; // [B, NB, CTX, H, D]
        let v_ctx = self.extract_block_context(&v, num_blocks)?; // [B, NB, CTX, H, D]

        // Queries: [B, H, NB, C, D]
        let queries = q_blk.permute((0, 3, 1, 2, 4))?.contiguous()?;
        let q_3d = queries.reshape((b * h * num_blocks, self.chunk_size, d))?;
        let k_3d = k_ctx
            .permute((0, 3, 1, 4, 2))? // [B, H, NB, D, CTX]
            .contiguous()?
            .reshape((b * h * num_blocks, d, self.context_size))?;
        let matrix_ac = q_3d
            .matmul(&k_3d)?
            .reshape((b, h, num_blocks, self.chunk_size, self.context_size))?;

        // Relative position keys: [1, pos_len, hidden] -> [pos_len, H, D] -> [B*H, D, pos_len]
        let rel_k = self
            .relative_k_proj
            .forward(&position_embeddings.to_dtype(orig_dtype)?)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        let pos_len = rel_k.dim(0)?;
        let rel_k_3d = rel_k
            .reshape((pos_len, h, d))?
            .permute((1, 2, 0))?
            .unsqueeze(0)?
            .broadcast_as((b, h, d, pos_len))?
            .contiguous()?
            .reshape((b * h, d, pos_len))?;
        let q_rel = queries.reshape((b * h, num_blocks * self.chunk_size, d))?;
        let matrix_bd = q_rel
            .matmul(&rel_k_3d)?
            .reshape((b, h, num_blocks, self.chunk_size, pos_len))?;
        let matrix_bd = self.rel_shift(&matrix_bd)?;

        let mut scores = (((matrix_ac + matrix_bd)? / self.softcap)?.tanh()? * self.softcap)?;
        if let Some(allowed) = allowed_mask_5d {
            let cond = allowed.broadcast_as(scores.shape())?;
            let invalid = Tensor::full(
                self.invalid_logits_value as f32,
                (),
                scores.device(),
            )?
            .broadcast_as(scores.shape())?;
            scores = cond.where_cond(&scores, &invalid)?;
        }

        let probs = ops::softmax_last_dim(&scores)?
            .reshape((b * h * num_blocks, self.chunk_size, self.context_size))?;
        let v_3d = v_ctx
            .permute((0, 3, 1, 2, 4))? // [B, H, NB, CTX, D]
            .contiguous()?
            .reshape((b * h * num_blocks, self.context_size, d))?;
        let ctx = probs
            .matmul(&v_3d)?
            .reshape((b, h, num_blocks, self.chunk_size, d))?
            .permute((0, 2, 3, 1, 4))?
            .contiguous()?
            .reshape((b, num_blocks * self.chunk_size, h * d))?
            .narrow(1, 0, seq_len)?
            .contiguous()?
            .to_dtype(orig_dtype)?;

        self.post.forward(&ctx)
    }
}

#[derive(Debug, Clone)]
pub struct Eg2AudioFeedForward {
    pub ffw_layer_1: Eg2ClippedLinear,
    pub ffw_layer_2: Eg2ClippedLinear,
    pub pre_layer_norm: Eg2RmsNorm,
    pub post_layer_norm: Eg2RmsNorm,
    pub gradient_clipping: f64,
    pub post_layer_scale: f64,
}

impl Eg2AudioFeedForward {
    pub fn load(cfg: &Eg2AudioConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2AudioConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            ffw_layer_1: Eg2ClippedLinear::load_with_fp8(
                h,
                h * 4,
                cfg.use_clipped_linears,
                vb.pp("ffw_layer_1"),
                workspace,
            )?,
            ffw_layer_2: Eg2ClippedLinear::load_with_fp8(
                h * 4,
                h,
                cfg.use_clipped_linears,
                vb.pp("ffw_layer_2"),
                workspace,
            )?,
            pre_layer_norm: Eg2RmsNorm::load(h, 1e-6, false, vb.pp("pre_layer_norm"))?,
            post_layer_norm: Eg2RmsNorm::load(h, 1e-6, false, vb.pp("post_layer_norm"))?,
            gradient_clipping: cfg.gradient_clipping,
            post_layer_scale: cfg.residual_weight,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gc = self.gradient_clipping.min(f32::MAX as f64);
        let h = x.clamp(-gc, gc)?;
        let h = self.pre_layer_norm.forward(&h)?;
        let h = ops::silu(&self.ffw_layer_1.forward(&h)?)?;
        let h = self.ffw_layer_2.forward(&h)?.clamp(-gc, gc)?;
        let h = (self.post_layer_norm.forward(&h)? * self.post_layer_scale)?;
        Ok((x + h)?)
    }
}

/// Vectorized causal depthwise 1D convolution (`lconv1d`) avoiding Candle's `groups=H` loop.
#[derive(Debug, Clone)]
pub struct Eg2AudioLightConv1d {
    pub pre_layer_norm: Eg2RmsNorm,
    pub linear_start: Eg2ClippedLinear,
    pub dw_taps: Vec<Tensor>, // kernel_size tensors of [1, H, 1]
    pub conv_norm: Eg2RmsNorm,
    pub linear_end: Eg2ClippedLinear,
    pub kernel_size: usize,
    pub gradient_clipping: f64,
}

impl Eg2AudioLightConv1d {
    pub fn load(cfg: &Eg2AudioConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2AudioConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let k = cfg.conv_kernel_size.max(1);
        let dw_w = vb
            .get((h, 1, k), "depthwise_conv1d.weight")
            .context("loading lconv1d.depthwise_conv1d.weight")?;
        let mut dw_taps = Vec::with_capacity(k);
        for ki in 0..k {
            dw_taps.push(
                dw_w.narrow(2, ki, 1)?
                    .reshape((1, h, 1))?
                    .contiguous()?,
            );
        }
        Ok(Self {
            pre_layer_norm: Eg2RmsNorm::load(h, cfg.rms_norm_eps, false, vb.pp("pre_layer_norm"))?,
            linear_start: Eg2ClippedLinear::load_with_fp8(
                h,
                h * 2,
                cfg.use_clipped_linears,
                vb.pp("linear_start"),
                workspace,
            )?,
            dw_taps,
            conv_norm: Eg2RmsNorm::load(h, cfg.rms_norm_eps, false, vb.pp("conv_norm"))?,
            linear_end: Eg2ClippedLinear::load_with_fp8(
                h,
                h,
                cfg.use_clipped_linears,
                vb.pp("linear_end"),
                workspace,
            )?,
            kernel_size: k,
            gradient_clipping: cfg.gradient_clipping,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq_len, h) = x.dims3()?;
        let norm_in = self.pre_layer_norm.forward(x)?;
        let gated = glu_last_dim(&self.linear_start.forward(&norm_in)?)?;
        let conv_in = gated.transpose(1, 2)?.contiguous()?; // [B, H, T]

        let left_pad = self.kernel_size.saturating_sub(1);
        let padded = if left_pad > 0 {
            let zeros = Tensor::zeros((b, h, left_pad), conv_in.dtype(), conv_in.device())?;
            Tensor::cat(&[&zeros, &conv_in], 2)?
        } else {
            conv_in
        };

        let mut acc = padded
            .narrow(2, 0, seq_len)?
            .broadcast_mul(&self.dw_taps[0])?;
        for (ki, tap) in self.dw_taps.iter().enumerate().skip(1) {
            let term = padded.narrow(2, ki, seq_len)?.broadcast_mul(tap)?;
            acc = (acc + term)?;
        }

        let gc = self.gradient_clipping.min(f32::MAX as f64);
        let conv_out = acc.transpose(1, 2)?.contiguous()?.clamp(-gc, gc)?;
        let h_out = ops::silu(&self.conv_norm.forward(&conv_out)?)?;
        let proj = self.linear_end.forward(&h_out)?;
        Ok((x + proj)?)
    }
}

#[derive(Debug, Clone)]
pub struct Eg2AudioLayer {
    pub feed_forward1: Eg2AudioFeedForward,
    pub self_attn: Eg2AudioAttention,
    pub lconv1d: Eg2AudioLightConv1d,
    pub feed_forward2: Eg2AudioFeedForward,
    pub norm_pre_attn: Eg2RmsNorm,
    pub norm_post_attn: Eg2RmsNorm,
    pub norm_out: Eg2RmsNorm,
    pub gradient_clipping: f64,
}

impl Eg2AudioLayer {
    pub fn load(cfg: &Eg2AudioConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2AudioConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            feed_forward1: Eg2AudioFeedForward::load_with_fp8(
                cfg,
                vb.pp("feed_forward1"),
                workspace,
            )?,
            self_attn: Eg2AudioAttention::load_with_fp8(cfg, vb.pp("self_attn"), workspace)?,
            lconv1d: Eg2AudioLightConv1d::load_with_fp8(cfg, vb.pp("lconv1d"), workspace)?,
            feed_forward2: Eg2AudioFeedForward::load_with_fp8(
                cfg,
                vb.pp("feed_forward2"),
                workspace,
            )?,
            norm_pre_attn: Eg2RmsNorm::load(h, 1e-6, false, vb.pp("norm_pre_attn"))?,
            norm_post_attn: Eg2RmsNorm::load(h, 1e-6, false, vb.pp("norm_post_attn"))?,
            norm_out: Eg2RmsNorm::load(h, 1e-6, false, vb.pp("norm_out"))?,
            gradient_clipping: cfg.gradient_clipping,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        position_embeddings: &Tensor,
        allowed_mask_5d: Option<&Tensor>,
    ) -> Result<Tensor> {
        let gc = self.gradient_clipping.min(f32::MAX as f64);
        let h1 = self.feed_forward1.forward(hidden_states)?;
        let normed_in = self.norm_pre_attn.forward(&h1.clamp(-gc, gc)?)?;
        let attn_out = self
            .self_attn
            .forward(&normed_in, position_embeddings, allowed_mask_5d)?;
        let post_attn = (self.norm_post_attn.forward(&attn_out.clamp(-gc, gc)?)? + h1)?;
        let conv_out = self.lconv1d.forward(&post_attn)?;
        let h2 = self.feed_forward2.forward(&conv_out)?;
        self.norm_out.forward(&h2.clamp(-gc, gc)?)
    }
}

#[derive(Debug, Clone)]
pub struct Eg2AudioOutput {
    pub audio_tokens: Tensor,            // [B, T_out, 1536] (`audio_tower.output_proj` output)
    pub projected_audio_embeds: Tensor,  // [B, T_out, 512] (`embed_audio` output)
    pub valid_audio_embeds: Vec<Tensor>, // per-item `[N_valid_i, 512]` matching mask stripping
    pub output_mask: Option<Vec<Vec<bool>>>,
}

/// Full `gemma4_audio` Conformer tower + `embed_audio` multimodal projection for `HerbEmbeddingGemma2`.
#[derive(Debug, Clone)]
pub struct Eg2AudioModel {
    pub config: Eg2AudioConfig,
    pub subsample_conv_projection: Eg2AudioSubsampleProjection,
    pub rel_pos_enc: Tensor,
    pub layers: Vec<Eg2AudioLayer>,
    pub output_proj: Linear,
    pub embedding_projection: Option<Linear>,
    pub dtype: DType,
    pub device: Device,
}

impl Eg2AudioModel {
    pub fn load(cfg: &Eg2AudioConfig, text_hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_tower_and_proj(
            cfg,
            text_hidden_size,
            vb.pp("audio_tower"),
            vb.pp("embed_audio"),
        )
    }

    /// Load only the `Gemma4AudioModel` encoder tower (used by `Herb150mGe2Graft` which applies
    /// `audio_proj: ModalityRMSMLPProjector` directly on valid `output_proj` tokens).
    pub fn load_tower_only(cfg: &Eg2AudioConfig, at_vb: VarBuilder) -> Result<Self> {
        Self::load_inner(cfg, at_vb, None)
    }

    /// Load `Eg2AudioModel` from explicit audio-tower and projector `VarBuilder` prefixes
    /// (supports both EG2 `audio_tower`/`embed_audio` and simple linear `audio_proj`).
    pub fn load_with_tower_and_proj(
        cfg: &Eg2AudioConfig,
        text_hidden_size: usize,
        at_vb: VarBuilder,
        proj_root_vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_inner(cfg, at_vb, Some((text_hidden_size, proj_root_vb)))
    }

    fn load_inner(
        cfg: &Eg2AudioConfig,
        at_vb: VarBuilder,
        proj_spec: Option<(usize, VarBuilder)>,
    ) -> Result<Self> {
        let dtype = at_vb.dtype();
        let device = at_vb.device().clone();
        let fp8_ws = Eg2Fp8Workspace::try_new_for_eg2(dtype, &device)?;

        let subsample_conv_projection = Eg2AudioSubsampleProjection::load_with_fp8(
            cfg,
            at_vb.pp("subsample_conv_projection"),
            fp8_ws.as_ref(),
        )?;
        let rel_pos_enc = build_audio_rel_pos_embeddings(cfg, dtype, &device)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Eg2AudioLayer::load_with_fp8(
                cfg,
                at_vb.pp(format!("layers.{i}")),
                fp8_ws.as_ref(),
            )?);
        }
        if fp8_ws.is_some() {
            tracing::info!(
                layers = cfg.num_hidden_layers,
                "Initialized native cuBLASLt FP8 E4M3FN Tensor Core weights on EG2 audio conformer"
            );
        }
        let output_proj = crate::model::nn_ops::linear_optional_bias(
            cfg.hidden_size,
            cfg.output_proj_dims,
            at_vb.pp("output_proj"),
        )
        .context("loading audio_tower.output_proj")?;
        let embedding_projection = match proj_spec {
            Some((text_hidden_size, proj_root_vb)) => {
                let proj_vb = if proj_root_vb.contains_tensor("embedding_projection.weight") {
                    proj_root_vb.pp("embedding_projection")
                } else if proj_root_vb.contains_tensor("proj.weight") {
                    proj_root_vb.pp("proj")
                } else {
                    proj_root_vb
                };
                Some(
                    crate::model::nn_ops::linear_optional_bias(
                        cfg.output_proj_dims,
                        text_hidden_size,
                        proj_vb,
                    )
                    .context("loading EG2 audio embedding_projection / audio_proj")?,
                )
            }
            None => None,
        };

        Ok(Self {
            config: cfg.clone(),
            subsample_conv_projection,
            rel_pos_enc,
            layers,
            output_proj,
            embedding_projection,
            dtype,
            device,
        })
    }

    pub fn load_from_safetensors(
        cfg: &Eg2AudioConfig,
        text_hidden_size: usize,
        safetensors_paths: &[impl AsRef<Path>],
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let paths: Vec<&Path> = safetensors_paths.iter().map(|p| p.as_ref()).collect();
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&paths, dtype, device)? };
        Self::load(cfg, text_hidden_size, vb)
    }

    /// Forward mel spectrograms `[B, T_mel, 128]` with optional `[B, T_mel]` validity mask (`true` = valid).
    pub fn forward_features(
        &self,
        input_features: &Tensor,
        input_features_mask: Option<&[Vec<bool>]>,
    ) -> Result<Eg2AudioOutput> {
        let (mut hidden_states, output_mask) = self
            .subsample_conv_projection
            .forward(&input_features.to_dtype(self.dtype)?, input_features_mask)?;
        let (b, seq_len, _h) = hidden_states.dims3()?;
        let allowed_mask_5d = Some(build_audio_blocked_allowed_mask(
            b,
            seq_len,
            &self.config,
            output_mask.as_deref(),
            &self.device,
        )?);

        for layer in &self.layers {
            hidden_states = layer.forward(
                &hidden_states,
                &self.rel_pos_enc,
                allowed_mask_5d.as_ref(),
            )?;
        }

        let audio_tokens = self.output_proj.forward(&hidden_states)?;
        let projected_audio_embeds = if let Some(ref emb_proj) = self.embedding_projection {
            let normed = rms_norm_unscaled(&audio_tokens, self.config.rms_norm_eps)?;
            emb_proj.forward(&normed)?
        } else {
            audio_tokens.clone()
        };

        let mut valid_audio_embeds = Vec::with_capacity(b);
        for bi in 0..b {
            let row = projected_audio_embeds.get(bi)?;
            if let Some(ref m_rows) = output_mask {
                let valid_idx: Vec<u32> = m_rows[bi]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &keep)| keep.then_some(i as u32))
                    .collect();
                if valid_idx.is_empty() {
                    valid_audio_embeds.push(Tensor::zeros(
                        (0, projected_audio_embeds.dim(2)?),
                        projected_audio_embeds.dtype(),
                        &self.device,
                    )?);
                } else {
                    let n_valid = valid_idx.len();
                    let idx_t = Tensor::from_vec(valid_idx, n_valid, &self.device)?;
                    valid_audio_embeds.push(row.index_select(&idx_t, 0)?.contiguous()?);
                }
            } else {
                valid_audio_embeds.push(row.contiguous()?);
            }
        }

        Ok(Eg2AudioOutput {
            audio_tokens,
            projected_audio_embeds,
            valid_audio_embeds,
            output_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_audio_cfg(use_clipped: bool) -> Eg2AudioConfig {
        Eg2AudioConfig {
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            output_proj_dims: 24,
            conv_kernel_size: 5,
            attention_chunk_size: 4,
            attention_context_left: 5,
            attention_context_right: 0,
            attention_logit_cap: 50.0,
            attention_invalid_logits_value: -1.0e9,
            use_clipped_linears: use_clipped,
            rms_norm_eps: 1e-6,
            residual_weight: 0.5,
            gradient_clipping: 1.0e10,
            subsampling_conv_channels: vec![8, 4],
            hidden_act: "silu".to_string(),
        }
    }

    fn insert_clipped(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        w_val: f32,
        bounds: (f32, f32, f32, f32),
        dev: &Device,
    ) -> Result<()> {
        let mut w_data = vec![0.0_f32; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                w_data[r * in_dim + c] = w_val * ((((r + c) % 5) as f32) - 2.0) * 0.05;
            }
        }
        map.insert(
            format!("{prefix}.linear.weight"),
            Tensor::from_vec(w_data, (out_dim, in_dim), dev)?,
        );
        map.insert(
            format!("{prefix}.input_min"),
            Tensor::from_vec(vec![bounds.0], (), dev)?,
        );
        map.insert(
            format!("{prefix}.input_max"),
            Tensor::from_vec(vec![bounds.1], (), dev)?,
        );
        map.insert(
            format!("{prefix}.output_min"),
            Tensor::from_vec(vec![bounds.2], (), dev)?,
        );
        map.insert(
            format!("{prefix}.output_max"),
            Tensor::from_vec(vec![bounds.3], (), dev)?,
        );
        Ok(())
    }

    #[test]
    fn clipped_linear_enforces_input_and_output_bounds() -> Result<()> {
        let dev = Device::Cpu;
        let mut map = HashMap::new();
        map.insert(
            "linear.weight".into(),
            Tensor::from_vec(vec![2.0_f32, 0.0, 0.0, 2.0], (2, 2), &dev)?,
        );
        map.insert("input_min".into(), Tensor::from_vec(vec![-0.5_f32], (), &dev)?);
        map.insert("input_max".into(), Tensor::from_vec(vec![1.0_f32], (), &dev)?);
        map.insert("output_min".into(), Tensor::from_vec(vec![-0.8_f32], (), &dev)?);
        map.insert("output_max".into(), Tensor::from_vec(vec![1.5_f32], (), &dev)?);
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let cl = Eg2ClippedLinear::load(2, 2, true, vb)?;
        let x = Tensor::from_vec(vec![-3.0_f32, 5.0], (1, 2), &dev)?;
        // input clamped -> [-0.5, 1.0]; *2 -> [-1.0, 2.0]; output clamped -> [-0.8, 1.5]
        let y = cl.forward(&x)?.to_vec2::<f32>()?;
        assert!((y[0][0] - (-0.8)).abs() < 1e-6);
        assert!((y[0][1] - 1.5).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn audio_blocked_mask_matches_left_context_and_padding_contract() -> Result<()> {
        let dev = Device::Cpu;
        let mut cfg = tiny_audio_cfg(true);
        cfg.attention_chunk_size = 12;
        cfg.attention_context_left = 13;
        cfg.attention_context_right = 0;

        let mut row = vec![true; 13];
        row.extend_from_slice(&[false, false]);
        let mask5 = build_audio_blocked_allowed_mask(1, 15, &cfg, Some(&[row]), &dev)?;
        assert_eq!(mask5.dims5()?, (1, 1, 2, 12, 24));
        let arr = mask5.squeeze(0)?.squeeze(0)?.to_vec3::<u8>()?;

        // q=0 -> only kv=0 (ctx idx 12)
        let q0_kv: Vec<isize> = (0..24)
            .filter(|&c| arr[0][0][c] == 1)
            .map(|c| c as isize - 12)
            .collect();
        assert_eq!(q0_kv, vec![0]);

        // q=12 (blk=1, qi=0) -> kv=1..=12
        let q12_kv: Vec<isize> = (0..24)
            .filter(|&c| arr[1][0][c] == 1)
            .map(|c| c as isize)
            .collect();
        assert_eq!(q12_kv, (1..=12).collect::<Vec<isize>>());

        // q=13 (blk=1, qi=1) -> padded kv=13 is masked out, only valid kv=2..=12 allowed
        let q13_kv: Vec<isize> = (0..24)
            .filter(|&c| arr[1][1][c] == 1)
            .map(|c| c as isize)
            .collect();
        assert_eq!(q13_kv, (2..=12).collect::<Vec<isize>>());

        // q=15 >= seq_len=15 -> all masked out
        assert!(arr[1][3].iter().all(|&v| v == 0));
        Ok(())
    }

    #[test]
    fn eg2_audio_model_synthetic_forward_shapes_and_causal_invariance() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_audio_cfg(true);
        let h = cfg.hidden_size;
        let out_d = cfg.output_proj_dims;
        let text_h = 12usize;
        let mut map = HashMap::new();

        // Subsample layers: [8, 1, 3, 3] and [4, 8, 3, 3]; mel features F=16 -> F/4*4 = 16 -> H=16
        map.insert(
            "audio_tower.subsample_conv_projection.layer0.conv.weight".into(),
            Tensor::full(0.05_f32, (8, 1, 3, 3), &dev)?,
        );
        map.insert(
            "audio_tower.subsample_conv_projection.layer0.norm.weight".into(),
            Tensor::ones(8, DType::F32, &dev)?,
        );
        map.insert(
            "audio_tower.subsample_conv_projection.layer1.conv.weight".into(),
            Tensor::full(0.05_f32, (4, 8, 3, 3), &dev)?,
        );
        map.insert(
            "audio_tower.subsample_conv_projection.layer1.norm.weight".into(),
            Tensor::ones(4, DType::F32, &dev)?,
        );
        let sub_in_dim = (cfg.subsampling_conv_channels[0] / 4) * cfg.subsampling_conv_channels[1];
        // Test mel bin count must satisfy (F/4 * c1) == sub_in_dim => F = c0 = 8
        map.insert(
            "audio_tower.subsample_conv_projection.input_proj_linear.weight".into(),
            Tensor::full(0.1_f32, (h, sub_in_dim), &dev)?,
        );

        let lp = "audio_tower.layers.0";
        for ff in ["feed_forward1", "feed_forward2"] {
            map.insert(format!("{lp}.{ff}.pre_layer_norm.weight"), Tensor::ones(h, DType::F32, &dev)?);
            map.insert(format!("{lp}.{ff}.post_layer_norm.weight"), Tensor::ones(h, DType::F32, &dev)?);
            insert_clipped(&mut map, &format!("{lp}.{ff}.ffw_layer_1"), h * 4, h, 0.2, (-10.0, 10.0, -10.0, 10.0), &dev)?;
            insert_clipped(&mut map, &format!("{lp}.{ff}.ffw_layer_2"), h, h * 4, 0.2, (-10.0, 10.0, -10.0, 10.0), &dev)?;
        }
        map.insert(format!("{lp}.norm_pre_attn.weight"), Tensor::ones(h, DType::F32, &dev)?);
        map.insert(format!("{lp}.norm_post_attn.weight"), Tensor::ones(h, DType::F32, &dev)?);
        map.insert(format!("{lp}.norm_out.weight"), Tensor::ones(h, DType::F32, &dev)?);
        for p in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.post"] {
            insert_clipped(&mut map, &format!("{lp}.{p}"), h, h, 0.3, (-10.0, 10.0, -10.0, 10.0), &dev)?;
        }
        map.insert(
            format!("{lp}.self_attn.relative_k_proj.weight"),
            Tensor::full(0.02_f32, (h, h), &dev)?,
        );
        map.insert(
            format!("{lp}.self_attn.per_dim_scale"),
            Tensor::zeros(h / cfg.num_attention_heads, DType::F32, &dev)?,
        );
        map.insert(format!("{lp}.lconv1d.pre_layer_norm.weight"), Tensor::ones(h, DType::F32, &dev)?);
        insert_clipped(&mut map, &format!("{lp}.lconv1d.linear_start"), h * 2, h, 0.25, (-10.0, 10.0, -10.0, 10.0), &dev)?;
        insert_clipped(&mut map, &format!("{lp}.lconv1d.linear_end"), h, h, 0.25, (-10.0, 10.0, -10.0, 10.0), &dev)?;
        map.insert(
            format!("{lp}.lconv1d.depthwise_conv1d.weight"),
            Tensor::full(0.1_f32, (h, 1, cfg.conv_kernel_size), &dev)?,
        );
        map.insert(format!("{lp}.lconv1d.conv_norm.weight"), Tensor::ones(h, DType::F32, &dev)?);

        map.insert("audio_tower.output_proj.weight".into(), Tensor::full(0.05_f32, (out_d, h), &dev)?);
        map.insert("audio_tower.output_proj.bias".into(), Tensor::zeros(out_d, DType::F32, &dev)?);
        map.insert("embed_audio.embedding_projection.weight".into(), Tensor::full(0.1_f32, (text_h, out_d), &dev)?);

        let vb = VarBuilder::from_tensors(map.clone(), DType::F32, &dev);
        let model = Eg2AudioModel::load(&cfg, text_h, vb)?;

        // Also verify BF16 CPU forward succeeds end-to-end (subsampling conv + Conformer + embed_audio).
        let bf16_map: HashMap<String, Tensor> = map
            .into_iter()
            .map(|(k, v)| Ok((k, v.to_dtype(DType::BF16)?)))
            .collect::<Result<_>>()?;
        let model_bf16 = Eg2AudioModel::load(&cfg, text_h, VarBuilder::from_tensors(bf16_map, DType::BF16, &dev))?;

        // T_mel = 20 frames x 8 mel bins -> subsample /4 = 5 frames
        let mel: Vec<f32> = (0..(20 * 8)).map(|i| ((i as f32) * 0.13).sin()).collect();
        let feat = Tensor::from_vec(mel, (1, 20, 8), &dev)?;
        let mut mask = vec![true; 16];
        mask.extend_from_slice(&[false; 4]); // mask / 4 -> [true; 4, false]

        let out_bf16 = model_bf16.forward_features(&feat, Some(&[mask.clone()]))?;
        assert_eq!(out_bf16.valid_audio_embeds[0].dims2()?, (4, text_h));

        let out = model.forward_features(&feat, Some(&[mask]))?;
        assert_eq!(out.audio_tokens.dims3()?, (1, 5, out_d));
        assert_eq!(out.projected_audio_embeds.dims3()?, (1, 5, text_h));
        assert_eq!(out.output_mask, Some(vec![vec![true, true, true, true, false]]));
        assert_eq!(out.valid_audio_embeds[0].dims2()?, (4, text_h));

        // Verify left-only attention + causal depthwise conv in layer0 are unaffected by modifying future frame t=4
        let rel = build_audio_rel_pos_embeddings(&cfg, DType::F32, &dev)?;
        let h_a = Tensor::from_vec((0..(5 * h)).map(|i| (i as f32) * 0.01).collect(), (1, 5, h), &dev)?;
        let mut h_b_vec: Vec<f32> = (0..(5 * h)).map(|i| (i as f32) * 0.01).collect();
        for x in &mut h_b_vec[(4 * h)..] {
            *x += 3.0;
        }
        let h_b = Tensor::from_vec(h_b_vec, (1, 5, h), &dev)?;
        let amask = build_audio_blocked_allowed_mask(1, 5, &cfg, None, &dev)?;
        let y_a = model.layers[0].forward(&h_a, &rel, Some(&amask))?.narrow(1, 0, 4)?;
        let y_b = model.layers[0].forward(&h_b, &rel, Some(&amask))?.narrow(1, 0, 4)?;
        let diff = (y_a - y_b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "Left-only Conformer leaked future token t=4 into t<4: {diff}");
        Ok(())
    }
}
