//! SigLIP2-Base NaFlex vision encoder + 2x2 PixelShuffle MLP projector for Herb-Omni.

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use std::collections::HashMap;
use std::sync::RwLock;

use crate::config::Siglip2VisionConfig;
use crate::media::PreprocessedImage;
use crate::model::nn_ops::{layer_norm_unparam, linear, sdpa_dense, LayerNorm};

struct Siglip2Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl Siglip2Attention {
    fn load(cfg: &Siglip2VisionConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let h = cfg.num_attention_heads;
        let hd = d / h;
        Ok(Self {
            q_proj: linear(d, d, vb.pp("q_proj"))?,
            k_proj: linear(d, d, vb.pp("k_proj"))?,
            v_proj: linear(d, d, vb.pp("v_proj"))?,
            out_proj: linear(d, d, vb.pp("out_proj"))?,
            num_heads: h,
            head_dim: hd,
            scale: (hd as f64).powf(-0.5),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq, d) = x.dims3()?;
        #[cfg(feature = "flash-attn")]
        if x.device().is_cuda()
            && ((self.head_dim == 64 && x.dtype() == DType::BF16)
                || (self.head_dim == 128 && matches!(x.dtype(), DType::BF16 | DType::F16)))
        {
            let q = self
                .q_proj
                .forward(x)?
                .reshape((b, seq, self.num_heads, self.head_dim))?
                .contiguous()?;
            let k = self
                .k_proj
                .forward(x)?
                .reshape((b, seq, self.num_heads, self.head_dim))?
                .contiguous()?;
            let v = self
                .v_proj
                .forward(x)?
                .reshape((b, seq, self.num_heads, self.head_dim))?
                .contiguous()?;
            let out = candle_flash_attn::flash_attn(&q, &k, &v, self.scale as f32, false)?
                .reshape((b, seq, d))?;
            return Ok(self.out_proj.forward(&out)?);
        }

        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let attn = sdpa_dense(&q, &k, &v, None, self.scale)?;
        let out = attn.transpose(1, 2)?.contiguous()?.reshape((b, seq, d))?;
        Ok(self.out_proj.forward(&out)?)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen(&self, x: &Tensor, cu_seqlens: &Tensor, max_seqlen: usize) -> Result<Tensor> {
        let (total_tok, d) = x.dims2()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((total_tok, self.num_heads, self.head_dim))?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((total_tok, self.num_heads, self.head_dim))?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((total_tok, self.num_heads, self.head_dim))?
            .contiguous()?;
        let out = candle_flash_attn::flash_attn_varlen(
            &q,
            &k,
            &v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            self.scale as f32,
            false,
        )?
        .reshape((total_tok, d))?;
        Ok(self.out_proj.forward(&out)?)
    }
}

struct Siglip2Mlp {
    fc1: Linear,
    fc2: Linear,
    use_tanh_gelu: bool,
}

impl Siglip2Mlp {
    fn load(cfg: &Siglip2VisionConfig, vb: VarBuilder) -> Result<Self> {
        let use_tanh_gelu = cfg.hidden_act.contains("tanh");
        Ok(Self {
            fc1: linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("fc1"))?,
            fc2: linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("fc2"))?,
            use_tanh_gelu,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(x)?;
        let h = if self.use_tanh_gelu {
            h.gelu()?
        } else {
            h.gelu_erf()?
        };
        Ok(self.fc2.forward(&h)?)
    }
}

struct Siglip2EncoderLayer {
    layer_norm1: LayerNorm,
    self_attn: Siglip2Attention,
    layer_norm2: LayerNorm,
    mlp: Siglip2Mlp,
}

impl Siglip2EncoderLayer {
    fn load(cfg: &Siglip2VisionConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            layer_norm1: LayerNorm::load(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            self_attn: Siglip2Attention::load(cfg, vb.pp("self_attn"))?,
            layer_norm2: LayerNorm::load(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            mlp: Siglip2Mlp::load(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.self_attn.forward(&self.layer_norm1.forward(x)?)?;
        let x = (x + h)?;
        let m = self.mlp.forward(&self.layer_norm2.forward(&x)?)?;
        Ok((x + m)?)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen(&self, x: &Tensor, cu_seqlens: &Tensor, max_seqlen: usize) -> Result<Tensor> {
        let h = self
            .self_attn
            .forward_varlen(&self.layer_norm1.forward(x)?, cu_seqlens, max_seqlen)?;
        let x = (x + h)?;
        let m = self.mlp.forward(&self.layer_norm2.forward(&x)?)?;
        Ok((x + m)?)
    }
}

pub struct Siglip2VisionEncoder {
    patch_embedding: Linear,
    pos_embed_f32: Tensor, // [num_patches, hidden_size] in FP32 for exact antialiased bilinear interp
    pos_embed_cache: RwLock<HashMap<(usize, usize), Tensor>>,
    grid_size: usize,
    layers: Vec<Siglip2EncoderLayer>,
    post_layernorm: LayerNorm,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub dtype: DType,
    pub device: Device,
}

impl Siglip2VisionEncoder {
    pub fn load(
        cfg: &Siglip2VisionConfig,
        vb: VarBuilder,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let pdim = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let emb_vb = vb.pp("embeddings");
        let patch_embedding = linear(pdim, cfg.hidden_size, emb_vb.pp("patch_embedding"))
            .context("loading vision_encoder.embeddings.patch_embedding")?;
        let pos_embed = emb_vb
            .get((cfg.num_patches, cfg.hidden_size), "position_embedding.weight")
            .context("loading vision_encoder.embeddings.position_embedding.weight")?
            .to_dtype(DType::F32)?;
        let grid_size = (cfg.num_patches as f64).sqrt().round() as usize;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(
                Siglip2EncoderLayer::load(cfg, vb.pp(format!("encoder.layers.{i}")))
                    .with_context(|| format!("loading vision_encoder layer {i}"))?,
            );
        }
        let post_layernorm =
            LayerNorm::load(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("post_layernorm"))
                .context("loading vision_encoder.post_layernorm")?;

        Ok(Self {
            patch_embedding,
            pos_embed_f32: pos_embed,
            pos_embed_cache: RwLock::new(HashMap::new()),
            grid_size,
            layers,
            post_layernorm,
            patch_size: cfg.patch_size,
            hidden_size: cfg.hidden_size,
            dtype,
            device: device.clone(),
        })
    }

    /// Exact match to `Siglip2VisionEmbeddings.resize_positional_embeddings` (bilinear, align_corners=False, antialias=True).
    fn resize_pos_embed(&self, hp: usize, wp: usize) -> Result<Tensor> {
        if let Ok(cache) = self.pos_embed_cache.read() {
            if let Some(cached) = cache.get(&(hp, wp)) {
                return Ok(cached.clone());
            }
        }

        let g = self.grid_size;
        let axis_weights = |out_size: usize| -> Vec<f32> {
            let scale = (g as f64) / (out_size as f64);
            let support = scale.max(1.0);
            let mut w = vec![0.0_f32; out_size * g];
            for o in 0..out_size {
                let center = (o as f64 + 0.5) * scale - 0.5;
                let mut sum = 0.0_f64;
                for s in 0..g {
                    let val = (1.0 - ((s as f64 - center).abs() / support)).max(0.0);
                    w[o * g + s] = val as f32;
                    sum += val;
                }
                if sum > 0.0 {
                    let inv = (1.0 / sum) as f32;
                    for s in 0..g {
                        w[o * g + s] *= inv;
                    }
                }
            }
            w
        };

        let wy = axis_weights(hp);
        let wx = axis_weights(wp);
        let n_out = hp * wp;
        let n_src = g * g;
        let mut weights = vec![0.0_f32; n_out * n_src];
        for r in 0..hp {
            for c in 0..wp {
                let dst_row = (r * wp + c) * n_src;
                for sy in 0..g {
                    let yw = wy[r * g + sy];
                    if yw == 0.0 {
                        continue;
                    }
                    let src_row = sy * g;
                    for sx in 0..g {
                        weights[dst_row + src_row + sx] = yw * wx[c * g + sx];
                    }
                }
            }
        }

        let w_t = Tensor::from_vec(weights, (n_out, n_src), &self.device)?;
        let resized = w_t.matmul(&self.pos_embed_f32)?.to_dtype(self.dtype)?; // [hp*wp, hidden_size]
        if let Ok(mut cache) = self.pos_embed_cache.write() {
            if cache.len() < 256 {
                cache.insert((hp, wp), resized.clone());
            }
        }
        Ok(resized)
    }

    /// Encode a single preprocessed image (`patches` of length `hp * wp * pdim`) -> `[hp * wp, hidden_size]`.
    pub fn forward_single(&self, patches: &[f32], hp: usize, wp: usize) -> Result<Tensor> {
        let n_p = hp * wp;
        let pdim = patches.len() / n_p.max(1);
        let pix = Tensor::from_slice(patches, (1, n_p, pdim), &self.device)?
            .to_dtype(self.dtype)?;
        let patch_emb = self.patch_embedding.forward(&pix)?; // [1, n_p, H]
        let pos_emb = self.resize_pos_embed(hp, wp)?.unsqueeze(0)?; // [1, n_p, H]
        let mut h = (patch_emb + pos_emb)?;
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        let out = self.post_layernorm.forward(&h)?;
        Ok(out.squeeze(0)?) // [n_p, H]
    }

    /// Encode a batch of variable-size preprocessed images.
    /// Uses packed varlen FlashAttention-2 on CUDA BF16/F16, or shape-grouped batching otherwise.
    pub fn forward_batch(&self, images: &[&PreprocessedImage]) -> Result<Vec<Tensor>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() == 1 {
            let im = images[0];
            return Ok(vec![self.forward_single(&im.patches, im.hp, im.wp)?]);
        }

        #[cfg(feature = "flash-attn")]
        if self.device.is_cuda()
            && self
                .layers
                .first()
                .map(|l| {
                    (l.self_attn.head_dim == 64 && self.dtype == DType::BF16)
                        || (l.self_attn.head_dim == 128
                            && matches!(self.dtype, DType::BF16 | DType::F16))
                })
                .unwrap_or(false)
        {
            let first = images[0];
            let pdim = first.patches.len() / (first.hp * first.wp).max(1);
            let total_tok: usize = images.iter().map(|im| im.hp * im.wp).sum();
            let mut flat_patches = Vec::with_capacity(total_tok * pdim);
            let mut pos_parts = Vec::with_capacity(images.len());
            let mut cu_seqlens_vec = Vec::with_capacity(images.len() + 1);
            cu_seqlens_vec.push(0u32);
            let mut max_seqlen = 0usize;
            let mut running = 0usize;

            for im in images {
                let n_p = im.hp * im.wp;
                flat_patches.extend_from_slice(&im.patches);
                pos_parts.push(self.resize_pos_embed(im.hp, im.wp)?);
                max_seqlen = max_seqlen.max(n_p);
                running += n_p;
                cu_seqlens_vec.push(running as u32);
            }

            let pix = Tensor::from_vec(flat_patches, (total_tok, pdim), &self.device)?
                .to_dtype(self.dtype)?;
            let patch_emb = self.patch_embedding.forward(&pix)?;
            let pos_emb = Tensor::cat(&pos_parts, 0)?;
            let cu_seqlens = Tensor::from_vec(cu_seqlens_vec, images.len() + 1, &self.device)?;

            let mut h = (patch_emb + pos_emb)?;
            for layer in &self.layers {
                h = layer.forward_varlen(&h, &cu_seqlens, max_seqlen)?;
            }
            let out_all = self.post_layernorm.forward(&h)?;

            let mut results = Vec::with_capacity(images.len());
            let mut offset = 0usize;
            for im in images {
                let n_p = im.hp * im.wp;
                results.push(out_all.narrow(0, offset, n_p)?);
                offset += n_p;
            }
            return Ok(results);
        }

        // Shape-grouped batching for CPU / Metal / FP32
        let mut groups: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (idx, im) in images.iter().enumerate() {
            groups.entry((im.hp, im.wp)).or_default().push(idx);
        }
        let mut out_slots: Vec<Option<Tensor>> = vec![None; images.len()];
        for ((hp, wp), idxs) in groups {
            if idxs.len() == 1 {
                let i = idxs[0];
                out_slots[i] = Some(self.forward_single(&images[i].patches, hp, wp)?);
                continue;
            }
            let bsz = idxs.len();
            let n_p = hp * wp;
            let pdim = images[idxs[0]].patches.len() / n_p.max(1);
            let mut flat = Vec::with_capacity(bsz * n_p * pdim);
            for &i in &idxs {
                flat.extend_from_slice(&images[i].patches);
            }
            let pix = Tensor::from_vec(flat, (bsz, n_p, pdim), &self.device)?
                .to_dtype(self.dtype)?;
            let patch_emb = self.patch_embedding.forward(&pix)?;
            let pos_emb = self.resize_pos_embed(hp, wp)?.unsqueeze(0)?;
            let mut h = patch_emb.broadcast_add(&pos_emb)?;
            for layer in &self.layers {
                h = layer.forward(&h)?;
            }
            let out_b = self.post_layernorm.forward(&h)?;
            for (local_b, &orig_i) in idxs.iter().enumerate() {
                out_slots[orig_i] = Some(out_b.i(local_b)?);
            }
        }
        Ok(out_slots.into_iter().map(|o| o.unwrap()).collect())
    }
}

pub struct NaFlexPixelShuffleProjector {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    out_scale_clamped: f64,
    pub img_start_embed: Tensor, // [1, text_dim]
    pub img_end_embed: Tensor,   // [1, text_dim]
    pub scale: usize,
    pub out_dim: usize,
}

impl NaFlexPixelShuffleProjector {
    pub fn load(
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        scale: usize,
        proj_vb: VarBuilder,
        root_vb: VarBuilder,
    ) -> Result<Self> {
        let packed_dim = in_dim * scale * scale;
        let norm = LayerNorm::load(packed_dim, 1e-5, proj_vb.pp("norm"))
            .context("loading vision_projector.norm")?;
        let fc1 = linear(packed_dim, hidden_dim, proj_vb.pp("fc1"))
            .context("loading vision_projector.fc1")?;
        let fc2 = linear(hidden_dim, out_dim, proj_vb.pp("fc2"))
            .context("loading vision_projector.fc2")?;
        let out_scale: f32 = proj_vb
            .get((), "out_scale")
            .context("loading vision_projector.out_scale")?
            .to_dtype(DType::F32)?
            .to_scalar()?;
        let out_scale_clamped = (out_scale as f64).clamp(-0.15, 0.15);

        let img_start_embed = root_vb
            .get((1, 1, out_dim), "img_start_embed")
            .context("loading img_start_embed")?
            .squeeze(0)?;
        let img_end_embed = root_vb
            .get((1, 1, out_dim), "img_end_embed")
            .context("loading img_end_embed")?
            .squeeze(0)?;

        Ok(Self {
            norm,
            fc1,
            fc2,
            out_scale_clamped,
            img_start_embed,
            img_end_embed,
            scale,
            out_dim,
        })
    }

    /// Project raw SigLIP2 patches `[hp * wp, in_dim]` -> `(projected [hg * wg, out_dim], hg, wg)`.
    pub fn project_single(&self, patch_tokens: &Tensor, hp: usize, wp: usize) -> Result<(Tensor, usize, usize)> {
        let (_, dim) = patch_tokens.dims2()?;
        let s = self.scale;
        let mut grid = patch_tokens.narrow(0, 0, hp * wp)?.reshape((hp, wp, dim))?;
        let pad_h = (s - (hp % s)) % s;
        let pad_w = (s - (wp % s)) % s;
        let hp_p = hp + pad_h;
        let wp_p = wp + pad_w;
        if pad_h > 0 {
            let z = Tensor::zeros((pad_h, wp, dim), grid.dtype(), grid.device())?;
            grid = Tensor::cat(&[grid, z], 0)?;
        }
        if pad_w > 0 {
            let z = Tensor::zeros((hp_p, pad_w, dim), grid.dtype(), grid.device())?;
            grid = Tensor::cat(&[grid, z], 1)?;
        }
        let hg = hp_p / s;
        let wg = wp_p / s;
        // [hg, s, wg, s, dim] -> permute(0, 2, 1, 3, 4) -> [hg*wg, dim*s*s]
        let packed = grid
            .reshape((hg, s, wg, s, dim))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((hg * wg, dim * s * s))?;

        let raw = self.fc2.forward(&self.fc1.forward(&self.norm.forward(&packed)?)?.gelu_erf()?)?;
        let normed = layer_norm_unparam(&raw, 1e-5)?;
        let scaled = (normed * self.out_scale_clamped)?;
        Ok((scaled, hg, wg))
    }

    /// Wrap projected tokens `[L, out_dim]` with `[img_start_embed, tokens, img_end_embed]`.
    pub fn wrap_with_boundaries(&self, projected: &Tensor) -> Result<Tensor> {
        let dtype = projected.dtype();
        let st = self.img_start_embed.to_dtype(dtype)?;
        let en = self.img_end_embed.to_dtype(dtype)?;
        Ok(Tensor::cat(&[st, projected.clone(), en], 0)?)
    }
}
