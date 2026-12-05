//! `gemma4_vision` (`167.76M`, 16L, H=768, axial 2D RoPE, 3x3 spatial pooler) + `embed_vision` +
//! `SpatialBoxHeadV3` (`k=3`) pipeline for `HerbEmbeddingGemma2` (`HER-16` M4a).
//!
//! Verified 1:1 against `transformers==5.24.1` `Gemma4VisionModel`, `EmbeddingGemma2MultimodalEmbedder`,
//! and `HerbEmbeddingGemma2.forward_box`:
//! - `Eg2VisionPatchEmbedder`: rescales `[0, 1]` -> `2 * (x - 0.5)` (`[-1, 1]`), projects `[768, 768]`,
//!   adds separable 2D `position_embedding_table` (`[2, 10240, 768]`), zeroes padded `(-1, -1)` patches.
//! - `Eg2VisionEncoder`: `16` bidirectional transformer layers (`num_heads=12`, `head_dim=64`, `gelu_pytorch_tanh`
//!   Gemma4ClippableLinear `.linear.weight` projections, 4 RMSNorms, `q_norm`/`k_norm`, parameterless `v_norm`
//!   with `with_scale=False`, `scaling=1.0`, and axial 2D RoPE at `rope_theta=100.0`).
//! - `Eg2VisionPooler`: 2D spatial average pooling over `k x k` (`3 x 3`) cells (`<= 280` tokens) scaled
//!   by `sqrt(768)` in FP32, plus `embed_vision` (`rms_norm_unscaled` -> `[512, 768]` linear).
//! - `Eg2VisionBoxPipeline`: splices `embed_vision` soft tokens into `<|image>...<image|>` text prompts,
//!   runs `Eg2TextModel::forward_embeds_with_taps`, and drives `SpatialBoxHeadV3` (`k=3`) using pre-pool
//!   `[hp*wp, 768]` vision patches + contextualized `[hg*wg, 512]` inline target tokens + question summary.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{rotary_emb, Linear, Module, VarBuilder};
use image::imageops::FilterType;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

use crate::config::{Eg2BackboneConfig, Eg2Config, Eg2VisionConfig};
use crate::model::eg2_text::{
    attention_mask_2d_to_additive, rms_norm_unscaled, tiled_sdpa_bidirectional, Eg2QkNorm,
    Eg2RmsNorm, Eg2TextModel,
};
use crate::model::omni_v3::{
    extract_spatial_box_grid_from_coords, BoxPredictionV3, SpatialBoxGridShape, SpatialBoxHeadV3,
};
use crate::model::quant::{try_rmsnorm_bf16_cuda, Eg2Fp8Workspace, Eg2Linear};
use crate::render::{Eg2PromptRenderer, render_value};

const VISION_SDPA_Q_BLOCK: usize = 256;
const VISION_SDPA_KV_BLOCK: usize = 512;

/// Exact port of `transformers.models.gemma4.image_processing_pil_gemma4.get_aspect_ratio_preserving_size`.
pub fn get_eg2_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || patch_size == 0 || pooling_kernel_size == 0 {
        bail!("Invalid image dimensions or patch parameters");
    }
    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches as f64) * ((patch_size * patch_size) as f64);
    let factor = (target_px / total_px).sqrt();
    let ideal_h = factor * (height as f64);
    let ideal_w = factor * (width as f64);
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_h = ((ideal_h / (side_mult as f64)).floor() as usize) * side_mult;
    let mut target_w = ((ideal_w / (side_mult as f64)).floor() as usize) * side_mult;
    if target_h == 0 && target_w == 0 {
        bail!("Image aspect ratio cannot fit inside side_mult={side_mult}");
    }
    let max_side_len = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = (((width as f64 / height as f64).floor() as usize) * side_mult).min(max_side_len);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = (((height as f64 / width as f64).floor() as usize) * side_mult).min(max_side_len);
    }
    if target_h * target_w > max_patches * patch_size * patch_size {
        bail!(
            "Resized [{target_h}x{target_w}] exceeds max_patches={max_patches} at patch_size={patch_size}"
        );
    }
    Ok((target_h.max(side_mult), target_w.max(side_mult)))
}

/// Pure-Rust Gemma4 image preprocessor (`[0, 1]` rescaled patches `[1, hp*wp, 768]` + `[1, hp*wp, 2]` coords).
pub fn preprocess_eg2_image_bytes(
    bytes: &[u8],
    cfg: &Eg2VisionConfig,
    device: &Device,
) -> Result<(Tensor, Tensor, SpatialBoxGridShape)> {
    if bytes.is_empty() {
        bail!("Empty image payload");
    }
    let dyn_img = image::load_from_memory(bytes).context("decoding image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let orig_w = rgb.width() as usize;
    let orig_h = rgb.height() as usize;
    let p = cfg.patch_size_or_default();
    let k = cfg.pooling_kernel_size.max(1);
    let max_soft = if cfg.default_output_length == 0 {
        280
    } else {
        cfg.default_output_length
    };
    let max_patches = max_soft * k * k;
    let (th, tw) = get_eg2_aspect_ratio_preserving_size(orig_h, orig_w, p, max_patches, k)?;
    let resized = if orig_h == th && orig_w == tw {
        rgb
    } else {
        image::imageops::resize(&rgb, tw as u32, th as u32, FilterType::CatmullRom)
    };

    let hp = th / p;
    let wp = tw / p;
    let pdim = p * p * 3;
    let raw = resized.as_raw();
    let mut patches = vec![0.0_f32; hp * wp * pdim];
    let mut coords = Vec::with_capacity(hp * wp * 2);
    let mut out_idx = 0usize;
    for py in 0..hp {
        for px in 0..wp {
            coords.push(px as i64);
            coords.push(py as i64);
            for dy in 0..p {
                let row_off = ((py * p + dy) * tw + px * p) * 3;
                for dx in 0..p {
                    let px_off = row_off + dx * 3;
                    patches[out_idx] = (raw[px_off] as f32) / 255.0;
                    patches[out_idx + 1] = (raw[px_off + 1] as f32) / 255.0;
                    patches[out_idx + 2] = (raw[px_off + 2] as f32) / 255.0;
                    out_idx += 3;
                }
            }
        }
    }

    let pv = Tensor::from_vec(patches, (1, hp * wp, pdim), device)?;
    let pos = Tensor::from_vec(coords, (1, hp * wp, 2), device)?;
    let grid = SpatialBoxGridShape {
        hp,
        wp,
        hg: (hp / k).max(1),
        wg: (wp / k).max(1),
        pooling_kernel_size: k,
    };
    Ok((pv, pos, grid))
}

fn parse_position_coords(pixel_position_ids: &Tensor) -> Result<(Vec<Vec<(i64, i64)>>, usize, usize)> {
    let (b, p, two) = pixel_position_ids
        .dims3()
        .context("pixel_position_ids must be 3D [B, P, 2]")?;
    if two != 2 {
        bail!("pixel_position_ids last dim must be 2, got {two}");
    }
    let raw = pixel_position_ids.to_dtype(DType::I64)?.to_vec3::<i64>()?;
    let coords = raw
        .into_iter()
        .map(|row| row.into_iter().map(|xy| (xy[0], xy[1])).collect())
        .collect();
    Ok((coords, b, p))
}

/// `Gemma4VisionPatchEmbedder` (`vision_tower.patch_embedder.*`).
#[derive(Debug, Clone)]
pub struct Eg2VisionPatchEmbedder {
    pub input_proj: Eg2Linear,
    pub position_embedding_table: Tensor, // [2, position_embedding_size, hidden_size]
    pub hidden_size: usize,
    pub patch_pixels: usize,
    pub dtype: DType,
    pub device: Device,
}

impl Eg2VisionPatchEmbedder {
    pub fn load(cfg: &Eg2VisionConfig, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2VisionConfig,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let p = cfg.patch_size_or_default();
        let patch_pixels = 3 * p * p;
        let pos_size = if cfg.position_embedding_size == 0 {
            10240
        } else {
            cfg.position_embedding_size
        };
        let dtype = vb.dtype();
        let device = vb.device().clone();
        let input_proj = Eg2Linear::load_no_bias(
            patch_pixels,
            cfg.hidden_size,
            vb.pp("input_proj"),
            workspace,
        )
        .context("loading vision_tower.patch_embedder.input_proj")?;
        let position_embedding_table = vb
            .get((2, pos_size, cfg.hidden_size), "position_embedding_table")
            .context("loading vision_tower.patch_embedder.position_embedding_table")?
            .contiguous()?;
        Ok(Self {
            input_proj,
            position_embedding_table,
            hidden_size: cfg.hidden_size,
            patch_pixels,
            dtype,
            device,
        })
    }

    /// Returns `(inputs_embeds [B, P, H], valid_mask_u32 [B, P])`.
    pub fn forward(
        &self,
        pixel_values: &Tensor,
        coords: &[Vec<(i64, i64)>],
    ) -> Result<(Tensor, Tensor)> {
        let dtype = self.dtype;
        let dev = &self.device;
        let (b, p, d_in) = pixel_values
            .dims3()
            .context("pixel_values must be 3D [B, P, 3*patch^2]")?;
        if d_in != self.patch_pixels || coords.len() != b {
            bail!(
                "Patch embed shape mismatch: pv=({b}, {p}, {d_in}), expected d_in={}, coords batch={}",
                self.patch_pixels,
                coords.len()
            );
        }

        let scaled_px = ((pixel_values.to_dtype(dtype)? - 0.5_f64)? * 2.0_f64)?;
        let proj = self.input_proj.forward(&scaled_px)?;

        let mut x_idx = Vec::with_capacity(b * p);
        let mut y_idx = Vec::with_capacity(b * p);
        let mut valid_u32 = Vec::with_capacity(b * p);
        let mut valid_f32 = Vec::with_capacity(b * p);
        for row in coords {
            if row.len() != p {
                bail!("Patch position length {} != {p}", row.len());
            }
            for &(x, y) in row {
                let is_pad = x == -1 && y == -1;
                x_idx.push(x.max(0) as u32);
                y_idx.push(y.max(0) as u32);
                valid_u32.push(if is_pad { 0_u32 } else { 1_u32 });
                valid_f32.push(if is_pad { 0.0_f32 } else { 1.0_f32 });
            }
        }

        let x_t = Tensor::from_vec(x_idx, b * p, dev)?;
        let y_t = Tensor::from_vec(y_idx, b * p, dev)?;
        let tab_x = self.position_embedding_table.i(0)?.to_dtype(dtype)?;
        let tab_y = self.position_embedding_table.i(1)?.to_dtype(dtype)?;
        let emb_x = tab_x.index_select(&x_t, 0)?.reshape((b, p, self.hidden_size))?;
        let emb_y = tab_y.index_select(&y_t, 0)?.reshape((b, p, self.hidden_size))?;
        let valid_f = Tensor::from_vec(valid_f32, (b, p, 1), dev)?.to_dtype(dtype)?;
        let pos_emb = (emb_x + emb_y)?.broadcast_mul(&valid_f)?;

        let inputs_embeds = (proj + pos_emb)?;
        let valid_mask = Tensor::from_vec(valid_u32, (b, p), dev)?;
        Ok((inputs_embeds, valid_mask))
    }
}

/// 2D axial RoPE tables matching `Gemma4VisionRotaryEmbedding` + `apply_multidimensional_rope`.
fn build_axial_2d_rope(
    coords: &[Vec<(i64, i64)>],
    head_dim: usize,
    theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let b = coords.len();
    let p = coords.first().map(|r| r.len()).unwrap_or(0);
    let spatial_dim = head_dim / 2;
    let half_spatial = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..half_spatial)
        .map(|i| (1.0_f64 / theta.powf(((2 * i) as f32 / (spatial_dim as f32)) as f64)) as f32)
        .collect();

    let cap = b * p * half_spatial;
    let mut cos_x = Vec::with_capacity(cap);
    let mut sin_x = Vec::with_capacity(cap);
    let mut cos_y = Vec::with_capacity(cap);
    let mut sin_y = Vec::with_capacity(cap);
    for row in coords {
        for &(px, py) in row {
            let fx = px as f32;
            let fy = py as f32;
            for &inv in &inv_freq {
                let ax = fx * inv;
                let ay = fy * inv;
                cos_x.push(ax.cos());
                sin_x.push(ax.sin());
                cos_y.push(ay.cos());
                sin_y.push(ay.sin());
            }
        }
    }
    let to_t = |v: Vec<f32>| -> Result<Tensor> {
        Ok(Tensor::from_vec(v, (b, p, half_spatial), device)?
            .to_dtype(dtype)?
            .contiguous()?)
    };
    Ok((to_t(cos_x)?, to_t(sin_x)?, to_t(cos_y)?, to_t(sin_y)?))
}

/// `Gemma4VisionAttention`: bias-free `.linear.weight` Q/K/V/O, Q/K RMSNorm + unscaled `v_norm`,
/// axial 2D RoPE (`rope_theta=100.0`), bidirectional attention at `scaling=1.0`.
#[derive(Debug, Clone)]
pub struct Eg2VisionAttention {
    pub q_proj: Eg2Linear,
    pub k_proj: Eg2Linear,
    pub v_proj: Eg2Linear,
    pub o_proj: Eg2Linear,
    pub qk_norm: Eg2QkNorm,
    v_norm_ones: Option<Tensor>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
}

impl Eg2VisionAttention {
    pub fn load(cfg: &Eg2VisionConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, layer_idx, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2VisionConfig,
        layer_idx: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let v_norm_ones =
            if vb.device().is_cuda() && vb.dtype() == DType::BF16 && cfg.head_dim % 8 == 0 {
                Some(Tensor::ones(cfg.head_dim, DType::BF16, vb.device())?)
            } else {
                None
            };
        Ok(Self {
            q_proj: Eg2Linear::load_no_bias(h, q_out, vb.pp("q_proj").pp("linear"), workspace)
                .with_context(|| format!("vision layer {layer_idx} q_proj"))?,
            k_proj: Eg2Linear::load_no_bias(h, kv_out, vb.pp("k_proj").pp("linear"), workspace)
                .with_context(|| format!("vision layer {layer_idx} k_proj"))?,
            v_proj: Eg2Linear::load_no_bias(h, kv_out, vb.pp("v_proj").pp("linear"), workspace)
                .with_context(|| format!("vision layer {layer_idx} v_proj"))?,
            o_proj: Eg2Linear::load_no_bias(q_out, h, vb.pp("o_proj").pp("linear"), workspace)
                .with_context(|| format!("vision layer {layer_idx} o_proj"))?,
            qk_norm: Eg2QkNorm::load(cfg.head_dim, cfg.rms_norm_eps, false, vb)
                .with_context(|| format!("vision layer {layer_idx} qk_norm"))?,
            v_norm_ones,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        cos_x: &Tensor,
        sin_x: &Tensor,
        cos_y: &Tensor,
        sin_y: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, p, _h) = hidden_states.dims3()?;
        let spatial_dim = self.head_dim / 2;

        // Project Q/K/V sharing 1 input quantization in FP8 mode and shape into [B, P, H*, D].
        let mut qkv =
            Eg2Linear::forward_same_input(&[&self.q_proj, &self.k_proj, &self.v_proj], hidden_states)?;
        let v_proj_out = qkv.pop().unwrap();
        let k_proj_out = qkv.pop().unwrap();
        let q_proj_out = qkv.pop().unwrap();
        let q = q_proj_out.reshape((b, p, self.num_heads, self.head_dim))?;
        let k = k_proj_out.reshape((b, p, self.num_kv_heads, self.head_dim))?;
        let v_raw = v_proj_out.reshape((b, p, self.num_kv_heads, self.head_dim))?;

        let q = self.qk_norm.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.qk_norm.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v_normed = if let Some(ref ones) = self.v_norm_ones {
            match try_rmsnorm_bf16_cuda(&v_raw, ones, self.rms_norm_eps as f32)? {
                Some(fast) => fast,
                None => rms_norm_unscaled(&v_raw, self.rms_norm_eps)?,
            }
        } else {
            rms_norm_unscaled(&v_raw, self.rms_norm_eps)?
        };

        let qx = rotary_emb::rope(&q.narrow(3, 0, spatial_dim)?.contiguous()?, cos_x, sin_x)?;
        let qy = rotary_emb::rope(&q.narrow(3, spatial_dim, spatial_dim)?.contiguous()?, cos_y, sin_y)?;
        let q = Tensor::cat(&[&qx, &qy], 3)?.contiguous()?;

        let kx = rotary_emb::rope(&k.narrow(3, 0, spatial_dim)?.contiguous()?, cos_x, sin_x)?;
        let ky = rotary_emb::rope(&k.narrow(3, spatial_dim, spatial_dim)?.contiguous()?, cos_y, sin_y)?;
        let k = Tensor::cat(&[&kx, &ky], 3)?.contiguous()?;

        #[cfg(feature = "flash-attn")]
        if pad_mask.is_none()
            && hidden_states.device().is_cuda()
            && self.num_heads == self.num_kv_heads
            && ((self.head_dim == 64 && hidden_states.dtype() == DType::BF16)
                || (self.head_dim == 128 && matches!(hidden_states.dtype(), DType::BF16 | DType::F16)))
        {
            let q_fa = q.transpose(1, 2)?.contiguous()?;
            let k_fa = k.transpose(1, 2)?.contiguous()?;
            let v_fa = v_normed.contiguous()?;
            // Gemma4VisionAttention explicitly uses scaling=1.0 (not 1/sqrt(head_dim)).
            let out_fa = candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, 1.0_f32, false)?
                .reshape((b, p, self.num_heads * self.head_dim))?;
            return self.o_proj.forward(&out_fa);
        }

        let v = v_normed.transpose(1, 2)?.contiguous()?;
        let attn = tiled_sdpa_bidirectional(
            &q,
            &k,
            &v,
            pad_mask,
            None,
            1.0,
            VISION_SDPA_Q_BLOCK,
            VISION_SDPA_KV_BLOCK,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, p, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

/// `Gemma4VisionMLP` (`gate_proj/up_proj/down_proj` with `.linear.weight` + `gelu_pytorch_tanh`).
#[derive(Debug, Clone)]
pub struct Eg2VisionMlp {
    pub gate_proj: Eg2Linear,
    pub up_proj: Eg2Linear,
    pub down_proj: Eg2Linear,
}

impl Eg2VisionMlp {
    pub fn load(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(hidden_size, intermediate_size, vb, None)
    }

    pub fn load_with_fp8(
        hidden_size: usize,
        intermediate_size: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: Eg2Linear::load_no_bias(
                hidden_size,
                intermediate_size,
                vb.pp("gate_proj").pp("linear"),
                workspace,
            )
            .context("loading vision mlp.gate_proj")?,
            up_proj: Eg2Linear::load_no_bias(
                hidden_size,
                intermediate_size,
                vb.pp("up_proj").pp("linear"),
                workspace,
            )
            .context("loading vision mlp.up_proj")?,
            down_proj: Eg2Linear::load_no_bias(
                intermediate_size,
                hidden_size,
                vb.pp("down_proj").pp("linear"),
                workspace,
            )
            .context("loading vision mlp.down_proj")?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut gu = Eg2Linear::forward_same_input(&[&self.gate_proj, &self.up_proj], x)?;
        let up = gu.pop().unwrap();
        let gate = gu.pop().unwrap().gelu()?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Single `Gemma4VisionEncoderLayer` block (4 RMSNorms + axial-RoPE attention + GeLU-tanh MLP).
#[derive(Debug, Clone)]
pub struct Eg2VisionEncoderLayer {
    pub self_attn: Eg2VisionAttention,
    pub mlp: Eg2VisionMlp,
    pub input_layernorm: Eg2RmsNorm,
    pub post_attention_layernorm: Eg2RmsNorm,
    pub pre_feedforward_layernorm: Eg2RmsNorm,
    pub post_feedforward_layernorm: Eg2RmsNorm,
}

impl Eg2VisionEncoderLayer {
    pub fn load(cfg: &Eg2VisionConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_fp8(cfg, layer_idx, vb, None)
    }

    pub fn load_with_fp8(
        cfg: &Eg2VisionConfig,
        layer_idx: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: Eg2VisionAttention::load_with_fp8(
                cfg,
                layer_idx,
                vb.pp("self_attn"),
                workspace,
            )?,
            mlp: Eg2VisionMlp::load_with_fp8(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("mlp"),
                workspace,
            )
            .with_context(|| format!("vision layer {layer_idx} mlp"))?,
            input_layernorm: Eg2RmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                false,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: Eg2RmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                false,
                vb.pp("post_attention_layernorm"),
            )?,
            pre_feedforward_layernorm: Eg2RmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                false,
                vb.pp("pre_feedforward_layernorm"),
            )?,
            post_feedforward_layernorm: Eg2RmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                false,
                vb.pp("post_feedforward_layernorm"),
            )?,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        cos_x: &Tensor,
        sin_x: &Tensor,
        cos_y: &Tensor,
        sin_y: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = hidden_states;
        let h_in = self.input_layernorm.forward(hidden_states)?;
        let attn = self.self_attn.forward(&h_in, cos_x, sin_x, cos_y, sin_y, pad_mask)?;
        let h = (residual + self.post_attention_layernorm.forward(&attn)?)?;

        let residual = &h;
        let pre_ff = self.pre_feedforward_layernorm.forward(&h)?;
        let mlp_out = self.mlp.forward(&pre_ff)?;
        Ok((residual + self.post_feedforward_layernorm.forward(&mlp_out)?)?)
    }
}

/// Output bundle returned per encoded image batch from [`Eg2VisionModel`].
#[derive(Debug, Clone)]
pub struct Eg2VisionOutput {
    /// Pre-pool high-res encoder patches `[hp*wp, vision_hidden_size]` (`768`) per image (for `SpatialBoxHeadV3`).
    pub pre_pool_patches: Vec<Tensor>,
    /// Post-pool `k x k` (`3 x 3`) soft tokens `[hg*wg, vision_hidden_size]` (`768`), scaled by `sqrt(768)`.
    pub pooler_outputs: Vec<Tensor>,
    /// Text-aligned embeddings `[hg*wg, text_hidden_size]` (`512`) from `embed_vision` (`rms_norm_unscaled` + linear).
    pub projected_vision_embeds: Vec<Tensor>,
    /// Spatial grid geometry `(hp, wp, hg, wg, pooling_kernel_size=3)` per image.
    pub grids: Vec<SpatialBoxGridShape>,
}

/// Complete `Gemma4VisionModel` (`vision_tower.*`) + `EmbeddingGemma2MultimodalEmbedder` (`embed_vision.*`).
pub struct Eg2VisionModel {
    pub config: Eg2VisionConfig,
    pub patch_embedder: Eg2VisionPatchEmbedder,
    pub layers: Vec<Eg2VisionEncoderLayer>,
    pub embedding_projection: Option<Linear>, // embed_vision.embedding_projection [512, 768] (None in graft mode)
    pub standardize_stats: Option<(Tensor, Tensor)>,
    pub rope_theta: f64,
    pub dtype: DType,
    pub device: Device,
}

impl Eg2VisionModel {
    pub fn load(cfg: &Eg2VisionConfig, text_hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_tower_and_proj(
            cfg,
            text_hidden_size,
            vb.pp("vision_tower"),
            vb.pp("embed_vision"),
        )
    }

    /// Load only the `Gemma4VisionModel` encoder tower (used by `Herb150mGe2Graft` which applies
    /// `vision_proj: ModalityRMSMLPProjector` directly on `pooler_outputs`).
    pub fn load_tower_only(cfg: &Eg2VisionConfig, vt_vb: VarBuilder) -> Result<Self> {
        Self::load_inner(cfg, vt_vb, None)
    }

    /// Load `Eg2VisionModel` from explicit vision-tower and projector `VarBuilder` prefixes
    /// (supports both EG2 `vision_tower`/`embed_vision` and simple linear `vision_proj`).
    pub fn load_with_tower_and_proj(
        cfg: &Eg2VisionConfig,
        text_hidden_size: usize,
        vt_vb: VarBuilder,
        proj_root_vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_inner(cfg, vt_vb, Some((text_hidden_size, proj_root_vb)))
    }

    fn load_inner(
        cfg: &Eg2VisionConfig,
        vt_vb: VarBuilder,
        proj_spec: Option<(usize, VarBuilder)>,
    ) -> Result<Self> {
        let dtype = vt_vb.dtype();
        let device = vt_vb.device().clone();
        let fp8_ws = Eg2Fp8Workspace::try_new_for_eg2(dtype, &device)?;

        let patch_embedder =
            Eg2VisionPatchEmbedder::load_with_fp8(cfg, vt_vb.pp("patch_embedder"), fp8_ws.as_ref())?;
        let enc_vb = if vt_vb.contains_tensor("encoder.layers.0.input_layernorm.weight") {
            vt_vb.pp("encoder")
        } else {
            vt_vb.clone()
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Eg2VisionEncoderLayer::load_with_fp8(
                cfg,
                i,
                enc_vb.pp(format!("layers.{i}")),
                fp8_ws.as_ref(),
            )?);
        }
        if fp8_ws.is_some() {
            tracing::info!(
                layers = cfg.num_hidden_layers,
                "Initialized native cuBLASLt FP8 E4M3FN Tensor Core weights on EG2 vision encoder"
            );
        }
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
                        cfg.hidden_size,
                        text_hidden_size,
                        proj_vb,
                    )
                    .context("loading EG2 vision embedding_projection / vision_proj")?,
                )
            }
            None => None,
        };

        let standardize_stats = if cfg.standardize {
            let bias = vt_vb.get(cfg.hidden_size, "std_bias")?.to_dtype(DType::F32)?;
            let scale = vt_vb.get(cfg.hidden_size, "std_scale")?.to_dtype(DType::F32)?;
            Some((bias, scale))
        } else {
            None
        };

        Ok(Self {
            config: cfg.clone(),
            patch_embedder,
            layers,
            embedding_projection,
            standardize_stats,
            rope_theta: cfg.rope_theta(),
            dtype,
            device,
        })
    }

    pub fn forward_patches(
        &self,
        pixel_values: &Tensor,
        pixel_position_ids: &Tensor,
    ) -> Result<Eg2VisionOutput> {
        let (coords, b, p) = parse_position_coords(pixel_position_ids)?;
        let (mut hidden_states, valid_mask_u32) =
            self.patch_embedder.forward(pixel_values, &coords)?;
        let pad_mask = attention_mask_2d_to_additive(&valid_mask_u32)?;
        let (cos_x, sin_x, cos_y, sin_y) = build_axial_2d_rope(
            &coords,
            self.config.head_dim,
            self.rope_theta,
            self.dtype,
            &self.device,
        )?;

        for layer in &self.layers {
            hidden_states = layer.forward(
                &hidden_states,
                &cos_x,
                &sin_x,
                &cos_y,
                &sin_y,
                pad_mask.as_ref(),
            )?;
        }

        let k = self.config.pooling_kernel_size.max(1);
        let root_h = (self.config.hidden_size as f64).sqrt();
        let mut pre_pool_patches = Vec::with_capacity(b);
        let mut pooler_outputs = Vec::with_capacity(b);
        let mut projected_vision_embeds = Vec::with_capacity(b);
        let mut grids = Vec::with_capacity(b);

        for bi in 0..b {
            let grid = extract_spatial_box_grid_from_coords(&coords[bi], k)?;
            let n_valid = grid.raw_patch_count();
            let n_soft = grid.pooled_token_count();
            let hs_bi = hidden_states.i(bi)?; // [P, H]

            // Extract valid unpadded pre-pool patches for SpatialBoxHeadV3
            let mut valid_indices = Vec::with_capacity(n_valid);
            let mut w_mat = vec![0.0_f32; n_soft * p];
            let inv_k2 = 1.0_f32 / ((k * k) as f32);
            for (p_idx, &(x, y)) in coords[bi].iter().enumerate() {
                if x >= 0 && y >= 0 {
                    valid_indices.push(p_idx as u32);
                    let gx = (x as usize) / k;
                    let gy = (y as usize) / k;
                    let cell = gy * grid.wg + gx;
                    if cell < n_soft {
                        w_mat[cell * p + p_idx] = inv_k2;
                    }
                }
            }
            if valid_indices.len() != n_valid {
                bail!(
                    "Valid patch count {} != grid hp*wp={n_valid} for image {bi}",
                    valid_indices.len()
                );
            }
            let idx_t = Tensor::from_vec(valid_indices, n_valid, &self.device)?;
            let pre_i = hs_bi
                .index_select(&idx_t, 0)?
                .to_dtype(DType::F32)?
                .contiguous()?;

            let pool_w = Tensor::from_vec(w_mat, (n_soft, p), &self.device)?;
            let mut pooled = (pool_w.matmul(&hs_bi.to_dtype(DType::F32)?)? * root_h)?;
            if let Some((ref bias, ref scale)) = self.standardize_stats {
                pooled = pooled.broadcast_sub(bias)?.broadcast_mul(scale)?;
            }
            let pooled_typed = pooled.to_dtype(self.dtype)?;
            let proj_i = if let Some(ref emb_proj) = self.embedding_projection {
                let normed_for_proj = rms_norm_unscaled(&pooled_typed, self.config.rms_norm_eps)?;
                emb_proj.forward(&normed_for_proj)?
            } else {
                pooled_typed.clone()
            };

            pre_pool_patches.push(pre_i);
            pooler_outputs.push(pooled_typed);
            projected_vision_embeds.push(proj_i);
            grids.push(grid);
        }

        Ok(Eg2VisionOutput {
            pre_pool_patches,
            pooler_outputs,
            projected_vision_embeds,
            grids,
        })
    }
}

/// Splice inline image embeddings (`[N_soft, H]`) into base text embeddings where `input_ids == image_token_id`.
pub fn splice_eg2_image_embeds(
    base_embeds: &Tensor,
    input_ids: &[u32],
    image_token_id: u32,
    image_embeds: &[Tensor],
) -> Result<(Tensor, Vec<(usize, usize)>)> {
    let (b, seq_len, h) = base_embeds
        .dims3()
        .context("splice_eg2_image_embeds expects 3D [1, L, H]")?;
    if b != 1 || input_ids.len() != seq_len {
        bail!("Batch/length mismatch in splice_eg2_image_embeds: b={b}, ids={}, seq={seq_len}", input_ids.len());
    }

    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < seq_len {
        if input_ids[i] == image_token_id {
            let start = i;
            while i < seq_len && input_ids[i] == image_token_id {
                i += 1;
            }
            spans.push((start, i));
        } else {
            i += 1;
        }
    }
    if spans.len() != image_embeds.len() {
        bail!(
            "Inline <image> span count {} != encoded images {}",
            spans.len(),
            image_embeds.len()
        );
    }
    if spans.is_empty() {
        return Ok((base_embeds.clone(), spans));
    }

    let dtype = base_embeds.dtype();
    let mut chunks: Vec<Tensor> = Vec::with_capacity(spans.len() * 2 + 1);
    let mut cursor = 0usize;
    for ((start, end), emb) in spans.iter().zip(image_embeds.iter()) {
        let (n_tok, eh) = emb.dims2()?;
        if n_tok != (end - start) || eh != h {
            bail!(
                "Image token span ({start}..{end}) len {} != embeds ({n_tok}, {eh}) for H={h}",
                end - start
            );
        }
        if *start > cursor {
            chunks.push(base_embeds.narrow(1, cursor, *start - cursor)?);
        }
        chunks.push(emb.to_dtype(dtype)?.unsqueeze(0)?);
        cursor = *end;
    }
    if cursor < seq_len {
        chunks.push(base_embeds.narrow(1, cursor, seq_len - cursor)?);
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    Ok((Tensor::cat(&refs, 1)?, spans))
}

#[derive(Debug, Clone)]
pub struct Eg2BoxRunResult {
    pub vision: Eg2VisionOutput,
    pub box_pred: BoxPredictionV3,
    pub input_ids: Vec<u32>,
    pub image_span: (usize, usize),
    pub question_span: (usize, usize),
}

/// Complete E2E EG2 vision + bidirectional text + `SpatialBoxHeadV3` (`k=3`) localization pipeline.
pub struct Eg2VisionBoxPipeline {
    pub eg2_config: Eg2Config,
    pub backbone_config: Eg2BackboneConfig,
    pub vision_model: Eg2VisionModel,
    pub text_model: Eg2TextModel,
    pub box_head: SpatialBoxHeadV3,
    pub tokenizer: Tokenizer,
    pub renderer: Eg2PromptRenderer,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub image_token_id: u32,
    pub pad_token_id: u32,
    pub device: Device,
    pub dtype: DType,
}

impl Eg2VisionBoxPipeline {
    pub fn load_from_paths(
        eg2_cfg_path: &Path,
        heads_safetensors: &Path,
        backbone_cfg_path: &Path,
        backbone_safetensors: &[std::path::PathBuf],
        tokenizer_path: &Path,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let eg2_config: Eg2Config = serde_json::from_str(
            &std::fs::read_to_string(eg2_cfg_path)
                .with_context(|| format!("reading {}", eg2_cfg_path.display()))?,
        )?;
        eg2_config.validate()?;

        let backbone_config: Eg2BackboneConfig = serde_json::from_str(
            &std::fs::read_to_string(backbone_cfg_path)
                .with_context(|| format!("reading {}", backbone_cfg_path.display()))?,
        )?;

        // SAFETY: read-only memory mapping of local safetensors weights.
        let trunk_vb = unsafe { VarBuilder::from_mmaped_safetensors(backbone_safetensors, dtype, device)? };
        let vision_model = Eg2VisionModel::load(
            &backbone_config.vision_config,
            backbone_config.text_config.hidden_size,
            trunk_vb,
        )?;
        let text_model = Eg2TextModel::load_from_safetensors(
            &backbone_config.text_config,
            backbone_safetensors,
            dtype,
            device,
        )?;

        // SAFETY: read-only memory mapping of local F32 head weights.
        let head_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&heads_safetensors.to_path_buf()),
                DType::F32,
                device,
            )?
        };
        let box_head = SpatialBoxHeadV3::load(
            backbone_config.vision_config.hidden_size,
            backbone_config.text_config.hidden_size,
            eg2_config.box_head_dim,
            head_vb.pp("box_head"),
        )
        .context("loading EG2 box_head.* SpatialBoxHeadV3")?;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tokenizer_path.display()))?;
        let boi_token_id = backbone_config.boi_token_id.unwrap_or(255_999);
        let eoi_token_id = backbone_config.eoi_token_id.unwrap_or(258_882);
        let image_token_id = backbone_config.image_token_id.unwrap_or(258_880);
        let pad_token_id = backbone_config.text_config.pad_token_id.unwrap_or(0);

        Ok(Self {
            eg2_config,
            backbone_config,
            vision_model,
            text_model,
            box_head,
            tokenizer,
            renderer: Eg2PromptRenderer::default(),
            boi_token_id,
            eoi_token_id,
            image_token_id,
            pad_token_id,
            device: device.clone(),
            dtype,
        })
    }

    /// Run single-image spatial box localization from already-preprocessed `[1, P, 768]` patches & coords.
    pub fn predict_box_from_patches(
        &self,
        pixel_values: &Tensor,
        image_position_ids: &Tensor,
        instructions: &str,
        state: Option<&Value>,
    ) -> Result<Eg2BoxRunResult> {
        let vision = self
            .vision_model
            .forward_patches(pixel_values, image_position_ids)?;
        let grid = *vision.grids.first().context("No vision grid returned")?;
        let n_soft = grid.pooled_token_count();

        let state_str = state
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let state_clean = state_str.trim();
        let inst_clean = instructions.trim();
        let inst_final = if inst_clean.is_empty() {
            "Locate target."
        } else {
            inst_clean
        };

        let expanded_img = format!(
            "<|image>{}<image|>",
            self.renderer.image_token.repeat(n_soft)
        );
        let prefix = if state_clean.is_empty() {
            format!("Target scene: {expanded_img}")
        } else {
            format!("Target scene: {expanded_img}\n{state_clean}")
        };
        let suffix = format!("\nQuestion: {inst_final}");
        let q_c_span = ("\nQuestion: ".len(), suffix.len());
        let full_prompt = format!("{prefix}{suffix}");

        let enc = self
            .tokenizer
            .encode(full_prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("box prompt tokenization failed: {e}"))?;
        let ids = enc.get_ids().to_vec();
        let offsets = enc.get_offsets().to_vec();
        let (q_span, _) = Eg2PromptRenderer::map_suffix_spans_from_offsets(
            &offsets,
            ids.len(),
            suffix.len(),
            q_c_span,
            &[],
        );

        let llm_ids: Vec<u32> = ids
            .iter()
            .map(|&id| {
                if id == self.image_token_id {
                    self.pad_token_id
                } else {
                    id
                }
            })
            .collect();
        let llm_t = Tensor::from_vec(llm_ids, (1, ids.len()), &self.device)?;
        let base_embeds = self.text_model.embed_tokens_scaled(&llm_t)?;
        let (spliced_embeds, img_spans) = splice_eg2_image_embeds(
            &base_embeds,
            &ids,
            self.image_token_id,
            &vision.projected_vision_embeds,
        )?;
        let (img_start, img_end) = *img_spans.first().context("Expected inline image token span")?;
        grid.validate_contextual_len("scene", img_end - img_start)?;

        let last_layer = self.text_model.layers.len().saturating_sub(1);
        let text_out =
            self.text_model
                .forward_embeds_with_taps(&spliced_embeds, None, Some(&[last_layer]))?;
        let last_hs = text_out.last_layer_hidden_states.i(0)?; // [L, 512]
        let ctx_vis = last_hs.narrow(0, img_start, n_soft)?.contiguous()?;
        let q_len = q_span.1.saturating_sub(q_span.0);
        let q_summary = if q_len > 0 {
            Some(last_hs.narrow(0, q_span.0, q_len)?.contiguous()?)
        } else {
            None
        };

        let box_pred = self.box_head.forward_single(
            &ctx_vis,
            grid.hg,
            grid.wg,
            &vision.pre_pool_patches[0],
            grid.hp,
            grid.wp,
            q_summary.as_ref(),
        )?;

        Ok(Eg2BoxRunResult {
            vision,
            box_pred,
            input_ids: ids,
            image_span: (img_start, img_end),
            question_span: q_span,
        })
    }

    /// End-to-end pure-Rust box prediction directly from raw encoded image bytes (PNG/JPEG/WebP/BMP).
    pub fn predict_box_from_image_bytes(
        &self,
        image_bytes: &[u8],
        instructions: &str,
        state: Option<&Value>,
    ) -> Result<Eg2BoxRunResult> {
        let (pv, pos, _grid) =
            preprocess_eg2_image_bytes(image_bytes, &self.backbone_config.vision_config, &self.device)?;
        self.predict_box_from_patches(&pv, &pos, instructions, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Eg2RopeSpec;
    use std::collections::HashMap;

    fn tiny_vision_config() -> Eg2VisionConfig {
        Eg2VisionConfig {
            hidden_size: 24,
            intermediate_size: 48,
            num_hidden_layers: 2,
            num_attention_heads: 3,
            num_key_value_heads: 3,
            head_dim: 8,
            pooling_kernel_size: 3,
            default_output_length: 12,
            patch_size: 4,
            position_embedding_size: 64,
            rms_norm_eps: 1e-6,
            standardize: false,
            rope_parameters: Some(Eg2RopeSpec {
                rope_theta: 100.0,
                rope_type: Some("axial".into()),
            }),
        }
    }

    #[test]
    fn eg2_vision_aspect_resize_and_axial_forward_with_padding() -> Result<()> {
        // Aspect resize: 192 x 144 -> side_mult=48, max_patches=2520 -> matches PIL processor multiples
        let (th, tw) = get_eg2_aspect_ratio_preserving_size(144, 192, 16, 2520, 3)?;
        assert_eq!(th % 48, 0);
        assert_eq!(tw % 48, 0);
        assert!((th / 16) * (tw / 16) <= 2520);

        let dev = Device::Cpu;
        let cfg = tiny_vision_config();
        let text_h = 16usize;
        let p = cfg.patch_size;
        let pdim = 3 * p * p;

        let det = |shape: Vec<usize>, seed: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + 1.0) * 0.19 + seed).sin()) * 0.08)
                .collect();
            Ok(Tensor::from_vec(v, shape, &dev)?)
        };
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        tensors.insert(
            "vision_tower.patch_embedder.input_proj.weight".into(),
            det(vec![cfg.hidden_size, pdim], 0.1)?,
        );
        tensors.insert(
            "vision_tower.patch_embedder.position_embedding_table".into(),
            det(vec![2, cfg.position_embedding_size, cfg.hidden_size], 0.2)?,
        );
        tensors.insert(
            "embed_vision.embedding_projection.weight".into(),
            det(vec![text_h, cfg.hidden_size], 0.3)?,
        );
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("vision_tower.encoder.layers.{i}");
            for nm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                tensors.insert(format!("{lp}.{nm}"), Tensor::ones(cfg.hidden_size, DType::F32, &dev)?);
            }
            tensors.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                Tensor::ones(cfg.head_dim, DType::F32, &dev)?,
            );
            tensors.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                Tensor::ones(cfg.head_dim, DType::F32, &dev)?,
            );
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.insert(
                    format!("{lp}.self_attn.{proj}.linear.weight"),
                    det(vec![cfg.hidden_size, cfg.hidden_size], i as f32 + 1.0)?,
                );
            }
            tensors.insert(
                format!("{lp}.mlp.gate_proj.linear.weight"),
                det(vec![cfg.intermediate_size, cfg.hidden_size], i as f32 + 2.0)?,
            );
            tensors.insert(
                format!("{lp}.mlp.up_proj.linear.weight"),
                det(vec![cfg.intermediate_size, cfg.hidden_size], i as f32 + 3.0)?,
            );
            tensors.insert(
                format!("{lp}.mlp.down_proj.linear.weight"),
                det(vec![cfg.hidden_size, cfg.intermediate_size], i as f32 + 4.0)?,
            );
        }

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let vis = Eg2VisionModel::load(&cfg, text_h, vb)?;

        // hp=3, wp=6 -> 18 valid patches + 9 padded patches (-1, -1) = 27 total
        // After k=3 pooling -> hg=1, wg=2 -> 2 pooled soft tokens
        let hp = 3usize;
        let wp = 6usize;
        let p_valid = hp * wp;
        let p_total = 27usize;
        let mut pv_vec = vec![0.0_f32; p_total * pdim];
        let mut pos_vec = Vec::with_capacity(p_total * 2);
        for y in 0..hp {
            for x in 0..wp {
                let idx = y * wp + x;
                for c in 0..pdim {
                    pv_vec[idx * pdim + c] = (((idx + c) as f32) * 0.13).sin() * 0.4 + 0.5;
                }
                pos_vec.push(x as i64);
                pos_vec.push(y as i64);
            }
        }
        for _ in p_valid..p_total {
            pos_vec.push(-1);
            pos_vec.push(-1);
        }

        let pv_pad = Tensor::from_vec(pv_vec[..].to_vec(), (1, p_total, pdim), &dev)?;
        let pos_pad = Tensor::from_vec(pos_vec[..].to_vec(), (1, p_total, 2), &dev)?;
        let out_pad = vis.forward_patches(&pv_pad, &pos_pad)?;

        assert_eq!(out_pad.grids[0], SpatialBoxGridShape { hp: 3, wp: 6, hg: 1, wg: 2, pooling_kernel_size: 3 });
        assert_eq!(out_pad.pre_pool_patches[0].dims2()?, (18, 24));
        assert_eq!(out_pad.pooler_outputs[0].dims2()?, (2, 24));
        assert_eq!(out_pad.projected_vision_embeds[0].dims2()?, (2, 16));

        // Verify zero padding leakage: unpadded [1, 18, pdim] must match padded valid tokens identically.
        let pv_unpad = Tensor::from_vec(pv_vec[..p_valid * pdim].to_vec(), (1, p_valid, pdim), &dev)?;
        let pos_unpad = Tensor::from_vec(pos_vec[..p_valid * 2].to_vec(), (1, p_valid, 2), &dev)?;
        let out_unpad = vis.forward_patches(&pv_unpad, &pos_unpad)?;

        let pre_diff = (&out_pad.pre_pool_patches[0] - &out_unpad.pre_pool_patches[0])?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let proj_diff = (&out_pad.projected_vision_embeds[0] - &out_unpad.projected_vision_embeds[0])?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(pre_diff < 1e-6, "padding leaked into pre_pool_patches (diff={pre_diff})");
        assert!(proj_diff < 1e-6, "padding leaked into projected_vision_embeds (diff={proj_diff})");

        // Verify pure-Rust image encoder + splice helper + SpatialBoxHeadV3 k=3 wiring
        let base = Tensor::zeros((1, 8, text_h), DType::F32, &dev)?;
        let (spliced, spans) = splice_eg2_image_embeds(
            &base,
            &[2, 255999, 258880, 258880, 258882, 10, 11, 1],
            258880,
            &out_unpad.projected_vision_embeds,
        )?;
        assert_eq!(spans, vec![(2, 4)]);
        assert_eq!(spliced.dims3()?, (1, 8, text_h));
        out_unpad.grids[0].validate_contextual_len("scene", spans[0].1 - spans[0].0)?;

        // Synthetic box head with k=3 grid (hp=3, wp=6, hg=1, wg=2)
        let mut bh_map: HashMap<String, Tensor> = HashMap::new();
        let d_b = 16usize;
        let vis_d = cfg.hidden_size;
        bh_map.insert("ctx_proj.0.weight".into(), Tensor::ones(text_h, DType::F32, &dev)?);
        bh_map.insert("ctx_proj.0.bias".into(), Tensor::zeros(text_h, DType::F32, &dev)?);
        bh_map.insert("ctx_proj.1.weight".into(), det(vec![d_b, text_h], 1.1)?);
        bh_map.insert("ctx_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("coarse_coord_proj.0.weight".into(), det(vec![d_b, 4], 1.2)?);
        bh_map.insert("coarse_coord_proj.0.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("coarse_coord_proj.2.weight".into(), det(vec![d_b, d_b], 1.3)?);
        bh_map.insert("coarse_coord_proj.2.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        for pfx in ["coarse_conv", "fpn_conv1", "fpn_conv2"] {
            bh_map.insert(format!("{pfx}.dw.weight"), det(vec![d_b, 1, 3, 3], 2.0)?);
            bh_map.insert(format!("{pfx}.dw.bias"), Tensor::zeros(d_b, DType::F32, &dev)?);
            bh_map.insert(format!("{pfx}.gn.weight"), Tensor::ones(d_b, DType::F32, &dev)?);
            bh_map.insert(format!("{pfx}.gn.bias"), Tensor::zeros(d_b, DType::F32, &dev)?);
            bh_map.insert(format!("{pfx}.pw1.weight"), det(vec![d_b * 2, d_b, 1, 1], 2.1)?);
            bh_map.insert(format!("{pfx}.pw1.bias"), Tensor::zeros(d_b * 2, DType::F32, &dev)?);
            bh_map.insert(format!("{pfx}.pw2.weight"), det(vec![d_b, d_b * 2, 1, 1], 2.2)?);
            bh_map.insert(format!("{pfx}.pw2.bias"), Tensor::zeros(d_b, DType::F32, &dev)?);
        }
        bh_map.insert("vis_proj.0.weight".into(), Tensor::ones(vis_d, DType::F32, &dev)?);
        bh_map.insert("vis_proj.0.bias".into(), Tensor::zeros(vis_d, DType::F32, &dev)?);
        bh_map.insert("vis_proj.1.weight".into(), det(vec![d_b, vis_d], 3.1)?);
        bh_map.insert("vis_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("vis_raw_proj.weight".into(), det(vec![d_b, vis_d], 3.2)?);
        bh_map.insert("mag_proj.weight".into(), det(vec![d_b, 1], 3.3)?);
        bh_map.insert("mag_proj.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("hi_coord_proj.0.weight".into(), det(vec![d_b, 4], 3.4)?);
        bh_map.insert("hi_coord_proj.0.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("hi_coord_proj.2.weight".into(), det(vec![d_b, d_b], 3.5)?);
        bh_map.insert("hi_coord_proj.2.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("fpn_fuse.0.weight".into(), det(vec![d_b, d_b * 2, 1, 1], 4.1)?);
        bh_map.insert("fpn_fuse.0.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("fpn_fuse.1.weight".into(), Tensor::ones(d_b, DType::F32, &dev)?);
        bh_map.insert("fpn_fuse.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("mask_head.0.weight".into(), det(vec![d_b, d_b, 3, 3], 4.2)?);
        bh_map.insert("mask_head.0.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("mask_head.1.weight".into(), Tensor::ones(d_b, DType::F32, &dev)?);
        bh_map.insert("mask_head.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("mask_head.3.weight".into(), det(vec![1, d_b, 1, 1], 4.3)?);
        bh_map.insert("mask_head.3.bias".into(), Tensor::zeros(1, DType::F32, &dev)?);
        for edge in ["x_head", "y_head"] {
            let e_in = d_b * 3 + 2;
            bh_map.insert(format!("{edge}.0.weight"), Tensor::ones(e_in, DType::F32, &dev)?);
            bh_map.insert(format!("{edge}.0.bias"), Tensor::zeros(e_in, DType::F32, &dev)?);
            bh_map.insert(format!("{edge}.1.weight"), det(vec![d_b, e_in], 5.1)?);
            bh_map.insert(format!("{edge}.1.bias"), Tensor::zeros(d_b, DType::F32, &dev)?);
            bh_map.insert(format!("{edge}.3.weight"), det(vec![4, d_b], 5.2)?);
            bh_map.insert(format!("{edge}.3.bias"), Tensor::zeros(4, DType::F32, &dev)?);
        }
        bh_map.insert("summary_proj.0.weight".into(), Tensor::ones(text_h, DType::F32, &dev)?);
        bh_map.insert("summary_proj.0.bias".into(), Tensor::zeros(text_h, DType::F32, &dev)?);
        bh_map.insert("summary_proj.1.weight".into(), det(vec![d_b, text_h], 6.1)?);
        bh_map.insert("summary_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        let c_in = d_b * 2 + 10;
        bh_map.insert("conf_head.0.weight".into(), Tensor::ones(c_in, DType::F32, &dev)?);
        bh_map.insert("conf_head.0.bias".into(), Tensor::zeros(c_in, DType::F32, &dev)?);
        bh_map.insert("conf_head.1.weight".into(), det(vec![d_b, c_in], 6.2)?);
        bh_map.insert("conf_head.1.bias".into(), Tensor::zeros(d_b, DType::F32, &dev)?);
        bh_map.insert("conf_head.3.weight".into(), det(vec![1, d_b], 6.3)?);
        bh_map.insert("conf_head.3.bias".into(), Tensor::zeros(1, DType::F32, &dev)?);

        let bh_vb = VarBuilder::from_tensors(bh_map, DType::F32, &dev);
        let box_head = SpatialBoxHeadV3::load(vis_d, text_h, d_b, bh_vb)?;
        let ctx_vis = out_unpad.projected_vision_embeds[0].clone(); // [2, 16]
        let q_sum = Tensor::ones((2, text_h), DType::F32, &dev)?;
        let pred = box_head.forward_single(
            &ctx_vis,
            1,
            2,
            &out_unpad.pre_pool_patches[0],
            hp,
            wp,
            Some(&q_sum),
        )?;
        assert!(pred.left >= 0.0 && pred.right <= 1.0 && pred.top >= 0.0 && pred.bottom <= 1.0);
        assert!(pred.left <= pred.right && pred.top <= pred.bottom);
        assert_eq!(pred.mask_prob.dims2()?, (hp, wp));
        Ok(())
    }

    #[test]
    fn eg2_vision_attention_bf16_flash_attn_matches_dense_sdpa_scale1() -> Result<()> {
        let dev = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        let cfg = Eg2VisionConfig {
            hidden_size: 768,
            intermediate_size: 1536,
            num_hidden_layers: 1,
            num_attention_heads: 12,
            num_key_value_heads: 12,
            head_dim: 64,
            pooling_kernel_size: 3,
            default_output_length: 280,
            patch_size: 16,
            position_embedding_size: 1024,
            rms_norm_eps: 1e-6,
            standardize: false,
            rope_parameters: None,
        };
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let det = |shape: Vec<usize>, seed: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + 1.0) * 0.037 + seed).sin()) * 0.05)
                .collect();
            Ok(Tensor::from_vec(v, shape, &dev)?.to_dtype(DType::BF16)?)
        };
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(format!("{proj}.linear.weight"), det(vec![h, h], 1.1)?);
        }
        tensors.insert("q_norm.weight".into(), Tensor::ones(hd, DType::BF16, &dev)?);
        tensors.insert("k_norm.weight".into(), Tensor::ones(hd, DType::BF16, &dev)?);

        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &dev);
        let attn = Eg2VisionAttention::load(&cfg, 0, vb)?;

        let p = 144usize;
        let coords_row: Vec<(i64, i64)> = (0..p).map(|idx| ((idx % 12) as i64, (idx / 12) as i64)).collect();
        let coords = vec![coords_row];
        let (cos_x, sin_x, cos_y, sin_y) = build_axial_2d_rope(&coords, hd, 100.0, DType::BF16, &dev)?;
        let x = det(vec![1, p, h], 3.7)?;

        // Calls flash_attn(..., 1.0, false) on CUDA+flash-attn builds; tiled_sdpa_bidirectional otherwise.
        let out_fast = attn.forward(&x, &cos_x, &sin_x, &cos_y, &sin_y, None)?;
        assert_eq!(out_fast.dtype(), DType::BF16);
        assert_eq!(out_fast.dims3()?, (1, p, h));

        // Explicit F32 dense SDPA reference at scaling=1.0 (catching any accidental 1/sqrt(64) mismatch).
        let spatial_dim = hd / 2;
        let q = attn.qk_norm.q_norm.forward(&attn.q_proj.forward(&x)?.reshape((1, p, 12, hd))?)?.transpose(1, 2)?.contiguous()?;
        let k = attn.qk_norm.k_norm.forward(&attn.k_proj.forward(&x)?.reshape((1, p, 12, hd))?)?.transpose(1, 2)?.contiguous()?;
        let v = rms_norm_unscaled(&attn.v_proj.forward(&x)?.reshape((1, p, 12, hd))?, cfg.rms_norm_eps)?.transpose(1, 2)?.contiguous()?;
        let q = Tensor::cat(
            &[
                &rotary_emb::rope(&q.narrow(3, 0, spatial_dim)?.contiguous()?, &cos_x, &sin_x)?,
                &rotary_emb::rope(&q.narrow(3, spatial_dim, spatial_dim)?.contiguous()?, &cos_y, &sin_y)?,
            ],
            3,
        )?
        .to_dtype(DType::F32)?;
        let k = Tensor::cat(
            &[
                &rotary_emb::rope(&k.narrow(3, 0, spatial_dim)?.contiguous()?, &cos_x, &sin_x)?,
                &rotary_emb::rope(&k.narrow(3, spatial_dim, spatial_dim)?.contiguous()?, &cos_y, &sin_y)?,
            ],
            3,
        )?
        .to_dtype(DType::F32)?;
        let v32 = v.to_dtype(DType::F32)?;
        let attn_ref = crate::model::nn_ops::sdpa_dense(&q, &k, &v32, None, 1.0)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, p, h))?
            .to_dtype(DType::BF16)?;
        let out_ref = attn.o_proj.forward(&attn_ref)?;

        let fast_f32 = out_fast.to_dtype(DType::F32)?;
        let ref_f32 = out_ref.to_dtype(DType::F32)?;
        let fast_max = fast_f32.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(fast_max > 1e-3, "expected non-zero Eg2VisionAttention output, got {fast_max}");

        let fast_flat = fast_f32.flatten_all()?;
        let ref_flat = ref_f32.flatten_all()?;
        let cos_sim = (&fast_flat * &ref_flat)?.sum_all()?.to_scalar::<f32>()?
            / (fast_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                * ref_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt());
        assert!(cos_sim > 0.9999, "FA2 vs dense SDPA (scale=1.0) cos_sim={cos_sim}");

        let max_diff = (&fast_f32 - &ref_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            max_diff < 2e-3,
            "Eg2VisionAttention FA2 vs dense SDPA (scale=1.0) max_diff={max_diff}"
        );

        // Guard against accidental default 1/sqrt(64) scaling instead of EG2 scaling=1.0.
        let wrong_scale_attn = crate::model::nn_ops::sdpa_dense(
            &q,
            &k,
            &v32,
            None,
            1.0 / (hd as f64).sqrt(),
        )?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((1, p, h))?
        .to_dtype(DType::BF16)?;
        let wrong_scale_out = attn.o_proj.forward(&wrong_scale_attn)?.to_dtype(DType::F32)?;
        let wrong_diff = (&fast_f32 - &wrong_scale_out)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            wrong_diff > max_diff * 5.0,
            "scaling=1.0 should diverge from 1/sqrt(64): wrong_diff={wrong_diff}, max_diff={max_diff}"
        );
        Ok(())
    }
}
