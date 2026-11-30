//! Dasheng-Base audio encoder + 4x temporal AvgPool1d MLP projector for Herb-Omni.

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use std::collections::HashMap;

use crate::config::DashengAudioConfig;
use crate::model::nn_ops::{layer_norm_unparam, linear, sdpa_dense, LayerNorm};

struct DashengAttention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl DashengAttention {
    fn load(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = dim / num_heads;
        Ok(Self {
            qkv: linear(dim, dim * 3, vb.pp("qkv"))?,
            proj: linear(dim, dim, vb.pp("proj"))?,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq, d) = x.dims3()?;
        #[cfg(feature = "flash-attn")]
        if x.device().is_cuda()
            && ((self.head_dim == 64 && x.dtype() == DType::BF16)
                || (self.head_dim == 128 && matches!(x.dtype(), DType::BF16 | DType::F16)))
        {
            let qkv = self.qkv.forward(x)?; // [b, seq, 3 * d]
            let q = qkv
                .narrow(2, 0, d)?
                .contiguous()?
                .reshape((b, seq, self.num_heads, self.head_dim))?;
            let k = qkv
                .narrow(2, d, d)?
                .contiguous()?
                .reshape((b, seq, self.num_heads, self.head_dim))?;
            let v = qkv
                .narrow(2, 2 * d, d)?
                .contiguous()?
                .reshape((b, seq, self.num_heads, self.head_dim))?;
            let out = candle_flash_attn::flash_attn(&q, &k, &v, self.scale as f32, false)?
                .reshape((b, seq, d))?;
            return Ok(self.proj.forward(&out)?);
        }

        let qkv = self
            .qkv
            .forward(x)?
            .reshape((b, seq, 3, self.num_heads, self.head_dim))?;
        let q = qkv.i((.., .., 0, .., ..))?.transpose(1, 2)?;
        let k = qkv.i((.., .., 1, .., ..))?.transpose(1, 2)?;
        let v = qkv.i((.., .., 2, .., ..))?.transpose(1, 2)?;
        let attn = sdpa_dense(&q, &k, &v, None, self.scale)?;
        let out = attn.transpose(1, 2)?.contiguous()?.reshape((b, seq, d))?;
        Ok(self.proj.forward(&out)?)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen(&self, x: &Tensor, cu_seqlens: &Tensor, max_seqlen: usize) -> Result<Tensor> {
        let (total_tok, d) = x.dims2()?;
        let qkv = self.qkv.forward(x)?; // [total_tok, 3 * d]
        let q = qkv
            .narrow(1, 0, d)?
            .contiguous()?
            .reshape((total_tok, self.num_heads, self.head_dim))?;
        let k = qkv
            .narrow(1, d, d)?
            .contiguous()?
            .reshape((total_tok, self.num_heads, self.head_dim))?;
        let v = qkv
            .narrow(1, 2 * d, d)?
            .contiguous()?
            .reshape((total_tok, self.num_heads, self.head_dim))?;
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
        Ok(self.proj.forward(&out)?)
    }
}

struct DashengMlp {
    fc1: Linear,
    fc2: Linear,
}

impl DashengMlp {
    fn load(dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: linear(dim, hidden_dim, vb.pp("fc1"))?,
            fc2: linear(hidden_dim, dim, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.fc2.forward(&self.fc1.forward(x)?.gelu_erf()?)?)
    }
}

struct DashengBlock {
    norm1: LayerNorm,
    attn: DashengAttention,
    norm2: LayerNorm,
    mlp: DashengMlp,
}

impl DashengBlock {
    fn load(dim: usize, num_heads: usize, mlp_ratio: f64, vb: VarBuilder) -> Result<Self> {
        let hidden = (dim as f64 * mlp_ratio).round() as usize;
        Ok(Self {
            norm1: LayerNorm::load(dim, 1e-6, vb.pp("norm1"))?,
            attn: DashengAttention::load(dim, num_heads, vb.pp("attn"))?,
            norm2: LayerNorm::load(dim, 1e-6, vb.pp("norm2"))?,
            mlp: DashengMlp::load(dim, hidden, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.attn.forward(&self.norm1.forward(x)?)?;
        let x = (x + h)?;
        let m = self.mlp.forward(&self.norm2.forward(&x)?)?;
        Ok((x + m)?)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen(&self, x: &Tensor, cu_seqlens: &Tensor, max_seqlen: usize) -> Result<Tensor> {
        let h = self
            .attn
            .forward_varlen(&self.norm1.forward(x)?, cu_seqlens, max_seqlen)?;
        let x = (x + h)?;
        let m = self.mlp.forward(&self.norm2.forward(&x)?)?;
        Ok((x + m)?)
    }
}

pub struct DashengAudioEncoder {
    /// Pre-folded FP32 BatchNorm2d inference scale `[1, n_mels, 1]`.
    bn_scale: Tensor,
    /// Pre-folded FP32 BatchNorm2d inference shift `[1, n_mels, 1]`.
    bn_shift: Tensor,
    /// Transposed patch Conv2d weight `[n_mels * patch_t, embed_dim]` in compute dtype.
    patch_w_t: Tensor,
    /// Patch Conv2d bias `[1, 1, embed_dim]` in compute dtype.
    patch_b: Tensor,
    /// `[max_time_patches, embed_dim]` in compute dtype.
    time_pos_embed: Tensor,
    /// `[1, embed_dim]` in compute dtype.
    freq_pos_embed: Tensor,
    blocks: Vec<DashengBlock>,
    norm: LayerNorm,

    pub embed_dim: usize,
    pub n_mels: usize,
    pub target_length: usize,
    pub patch_t: usize,
    pub dtype: DType,
    pub device: Device,
}

impl DashengAudioEncoder {
    pub fn load(
        cfg: &DashengAudioConfig,
        vb: VarBuilder,
        vb_f32: VarBuilder,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let bn_vb = vb_f32.pp("init_bn.1");
        let bn_w = bn_vb
            .get(cfg.n_mels, "weight")
            .context("loading audio_encoder.init_bn.1.weight")?;
        let bn_b = bn_vb
            .get(cfg.n_mels, "bias")
            .context("loading audio_encoder.init_bn.1.bias")?;
        let bn_mean = bn_vb
            .get(cfg.n_mels, "running_mean")
            .context("loading audio_encoder.init_bn.1.running_mean")?;
        let bn_var = bn_vb
            .get(cfg.n_mels, "running_var")
            .context("loading audio_encoder.init_bn.1.running_var")?;

        let inv_std = (bn_var + 1e-5_f64)?.sqrt()?.recip()?;
        let scale_1d = bn_w.broadcast_mul(&inv_std)?;
        let shift_1d = bn_b.broadcast_sub(&bn_mean.broadcast_mul(&scale_1d)?)?;
        let bn_scale = scale_1d.reshape((1, cfg.n_mels, 1))?;
        let bn_shift = shift_1d.reshape((1, cfg.n_mels, 1))?;

        let pf = cfg.patch_size[0];
        let pt = cfg.patch_size[1];
        let conv_w = vb
            .get((cfg.embed_dim, 1, pf, pt), "patch_embed.proj.weight")
            .context("loading audio_encoder.patch_embed.proj.weight")?;
        let patch_w_t = conv_w
            .reshape((cfg.embed_dim, pf * pt))?
            .t()?
            .contiguous()?;
        let patch_b = vb
            .get(cfg.embed_dim, "patch_embed.proj.bias")
            .context("loading audio_encoder.patch_embed.proj.bias")?
            .reshape((1, 1, cfg.embed_dim))?;

        let grid_t = cfg.target_length / cfg.patch_stride[1];
        let time_pos_embed = vb
            .get((1, cfg.embed_dim, 1, grid_t), "time_pos_embed")
            .context("loading audio_encoder.time_pos_embed")?
            .squeeze(0)?
            .squeeze(1)?
            .t()?
            .contiguous()?; // [grid_t, embed_dim]
        let freq_pos_embed = vb
            .get((1, cfg.embed_dim, 1, 1), "freq_pos_embed")
            .context("loading audio_encoder.freq_pos_embed")?
            .reshape((1, cfg.embed_dim))?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(
                DashengBlock::load(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, vb.pp(format!("blocks.{i}")))
                    .with_context(|| format!("loading audio_encoder block {i}"))?,
            );
        }
        let norm = LayerNorm::load(cfg.embed_dim, 1e-6, vb.pp("norm"))
            .context("loading audio_encoder.norm")?;

        Ok(Self {
            bn_scale,
            bn_shift,
            patch_w_t,
            patch_b,
            time_pos_embed,
            freq_pos_embed,
            blocks,
            norm,
            embed_dim: cfg.embed_dim,
            n_mels: cfg.n_mels,
            target_length: cfg.target_length,
            patch_t: pt,
            dtype,
            device: device.clone(),
        })
    }

    fn forward_features(&self, x_chunks: &Tensor) -> Result<Tensor> {
        // x_chunks: [S, n_mels, T] in FP32 -> cast to compute dtype
        let (s_cnt, f_dim, t_len) = x_chunks.dims3()?;
        let n_tok = t_len / self.patch_t;
        let x_cast = x_chunks
            .narrow(2, 0, n_tok * self.patch_t)?
            .to_dtype(self.dtype)?;
        // Equivalent to Conv2d(1, embed_dim, k=(64, 4), s=(64, 4)):
        // [S, 64, n_tok, 4] -> [S, n_tok, 64, 4] -> [S, n_tok, 256] @ [256, 768] + bias
        let patches = x_cast
            .reshape((s_cnt, f_dim, n_tok, self.patch_t))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((s_cnt * n_tok, f_dim * self.patch_t))?;
        let mut h = patches
            .matmul(&self.patch_w_t)?
            .reshape((s_cnt, n_tok, self.embed_dim))?
            .broadcast_add(&self.patch_b)?;

        let t_pos = self.time_pos_embed.narrow(0, 0, n_tok)?.unsqueeze(0)?;
        let f_pos = self.freq_pos_embed.unsqueeze(0)?;
        h = h.broadcast_add(&t_pos)?.broadcast_add(&f_pos)?;

        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        Ok(self.norm.forward(&h)?) // [S, n_tok, embed_dim]
    }

    fn prepare_clip_chunks(&self, mel_64_x_t: &[f32], t_mel: usize) -> Result<(Vec<Tensor>, usize)> {
        let x = Tensor::from_slice(mel_64_x_t, (1, self.n_mels, t_mel), &self.device)?;
        // Apply FP32 init_bn
        let mut x = x
            .broadcast_mul(&self.bn_scale)?
            .broadcast_add(&self.bn_shift)?;

        let mut cur_t = t_mel;
        if cur_t < self.patch_t {
            let pad = Tensor::zeros(
                (1, self.n_mels, self.patch_t - cur_t),
                DType::F32,
                &self.device,
            )?;
            x = Tensor::cat(&[x, pad], 2)?;
            cur_t = self.patch_t;
        }

        if cur_t <= self.target_length {
            return Ok((vec![x], 0));
        }

        // Split into target_length chunks matching modeling_dasheng.py lines 153-170
        let mut splits: Vec<Tensor> = Vec::new();
        let mut offset = 0usize;
        let mut padding_start = 0usize;
        while offset < cur_t {
            let rem = cur_t - offset;
            if rem >= self.target_length {
                splits.push(x.narrow(2, offset, self.target_length)?);
                offset += self.target_length;
            } else {
                let tail = x.narrow(2, offset, rem)?;
                let pad = Tensor::zeros(
                    (1, self.n_mels, self.target_length - rem),
                    DType::F32,
                    &self.device,
                )?;
                splits.push(Tensor::cat(&[tail, pad], 2)?);
                padding_start = (cur_t / self.patch_t).max(1);
                break;
            }
        }
        Ok((splits, padding_start))
    }

    #[cfg(feature = "flash-attn")]
    fn embed_single_chunk(&self, x_1_f_t: &Tensor) -> Result<Tensor> {
        let (_, f_dim, t_len) = x_1_f_t.dims3()?;
        let n_tok = t_len / self.patch_t;
        let x_cast = x_1_f_t
            .narrow(2, 0, n_tok * self.patch_t)?
            .to_dtype(self.dtype)?;
        let patches = x_cast
            .reshape((f_dim, n_tok, self.patch_t))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n_tok, f_dim * self.patch_t))?;
        let h = patches
            .matmul(&self.patch_w_t)?
            .broadcast_add(&self.patch_b.squeeze(0)?)?;
        let t_pos = self.time_pos_embed.narrow(0, 0, n_tok)?;
        Ok(h.broadcast_add(&t_pos)?.broadcast_add(&self.freq_pos_embed)?)
    }

    /// Encode a single clip log-mel `[64, T_mel]` (row-major `f32`) -> `[T_patches, embed_dim]`.
    pub fn forward_single(&self, mel_64_x_t: &[f32], t_mel: usize) -> Result<Tensor> {
        let (splits, padding_start) = self.prepare_clip_chunks(mel_64_x_t, t_mel)?;
        if splits.len() == 1 {
            let feats = self.forward_features(&splits[0])?;
            return Ok(feats.squeeze(0)?); // [T_patches, embed_dim]
        }

        let stacked = Tensor::cat(&splits, 0)?; // [S, n_mels, target_length]
        let feats = self.forward_features(&stacked)?; // [S, target_length/4, embed_dim]
        let (s_cnt, chunk_toks, d) = feats.dims3()?;
        let flat = feats.reshape((s_cnt * chunk_toks, d))?;
        if padding_start > 0 && padding_start < s_cnt * chunk_toks {
            Ok(flat.narrow(0, 0, padding_start)?)
        } else {
            Ok(flat)
        }
    }

    /// Encode a batch of variable-length audio log-mels.
    /// Uses packed varlen FlashAttention-2 on CUDA BF16/F16, or length-grouped batching otherwise.
    pub fn forward_batch(&self, audios: &[(&[f32], usize)]) -> Result<Vec<Tensor>> {
        if audios.is_empty() {
            return Ok(Vec::new());
        }
        if audios.len() == 1 {
            return Ok(vec![self.forward_single(audios[0].0, audios[0].1)?]);
        }

        let mut all_chunks: Vec<Tensor> = Vec::new();
        let mut clip_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(audios.len()); // (start_chunk, n_chunks, padding_start)
        for &(mel, t_mel) in audios {
            let (splits, padding_start) = self.prepare_clip_chunks(mel, t_mel)?;
            let start = all_chunks.len();
            let count = splits.len();
            all_chunks.extend(splits);
            clip_ranges.push((start, count, padding_start));
        }

        let chunk_outputs: Vec<Tensor> = {
            #[cfg(feature = "flash-attn")]
            let fa2_out: Option<Vec<Tensor>> = if self.device.is_cuda()
                && self
                    .blocks
                    .first()
                    .map(|b| {
                        (b.attn.head_dim == 64 && self.dtype == DType::BF16)
                            || (b.attn.head_dim == 128
                                && matches!(self.dtype, DType::BF16 | DType::F16))
                    })
                    .unwrap_or(false)
            {
                    let mut tok_parts = Vec::with_capacity(all_chunks.len());
                    let mut chunk_lens = Vec::with_capacity(all_chunks.len());
                    let mut cu_seqlens_vec = Vec::with_capacity(all_chunks.len() + 1);
                    cu_seqlens_vec.push(0u32);
                    let mut max_seqlen = 0usize;
                    let mut running = 0usize;
                    for ch in &all_chunks {
                        let emb = self.embed_single_chunk(ch)?;
                        let n_tok = emb.dim(0)?;
                        tok_parts.push(emb);
                        chunk_lens.push(n_tok);
                        max_seqlen = max_seqlen.max(n_tok);
                        running += n_tok;
                        cu_seqlens_vec.push(running as u32);
                    }
                    let mut h = Tensor::cat(&tok_parts, 0)?; // [total_tok, embed_dim]
                    let cu_seqlens =
                        Tensor::from_vec(cu_seqlens_vec, all_chunks.len() + 1, &self.device)?;
                    for blk in &self.blocks {
                        h = blk.forward_varlen(&h, &cu_seqlens, max_seqlen)?;
                    }
                    let h = self.norm.forward(&h)?;
                    let mut outs = Vec::with_capacity(all_chunks.len());
                    let mut off = 0usize;
                    for n_tok in chunk_lens {
                        outs.push(h.narrow(0, off, n_tok)?);
                        off += n_tok;
                    }
                    Some(outs)
                } else {
                    None
                };
            #[cfg(not(feature = "flash-attn"))]
            let fa2_out: Option<Vec<Tensor>> = None;

            if let Some(outs) = fa2_out {
                outs
            } else {
                // Group chunks by exact quantized token length (n_tok * patch_t) for batched forward
                let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
                for (ci, ch) in all_chunks.iter().enumerate() {
                    let t_len = ch.dim(2)?;
                    let eff_t = (t_len / self.patch_t) * self.patch_t;
                    groups.entry(eff_t).or_default().push(ci);
                }
                let mut slots: Vec<Option<Tensor>> = vec![None; all_chunks.len()];
                for (eff_t, idxs) in groups {
                    let mut parts = Vec::with_capacity(idxs.len());
                    for &ci in &idxs {
                        parts.push(all_chunks[ci].narrow(2, 0, eff_t)?);
                    }
                    let stacked = Tensor::cat(&parts, 0)?; // [G, n_mels, eff_t]
                    let feats = self.forward_features(&stacked)?; // [G, n_tok, embed_dim]
                    for (local_i, &ci) in idxs.iter().enumerate() {
                        slots[ci] = Some(feats.i(local_i)?);
                    }
                }
                slots.into_iter().map(|s| s.unwrap()).collect()
            }
        };

        let mut results = Vec::with_capacity(audios.len());
        for (start, count, padding_start) in clip_ranges {
            let flat = if count == 1 {
                chunk_outputs[start].clone()
            } else {
                Tensor::cat(&chunk_outputs[start..(start + count)], 0)?
            };
            let total_tok = flat.dim(0)?;
            if padding_start > 0 && padding_start < total_tok {
                results.push(flat.narrow(0, 0, padding_start)?);
            } else {
                results.push(flat);
            }
        }
        Ok(results)
    }
}

pub struct DashengAudioProjector {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    out_scale_clamped: f64,
    pub aud_start_embed: Tensor, // [1, text_dim]
    pub aud_end_embed: Tensor,   // [1, text_dim]
    pub pool_stride: usize,
    pub out_dim: usize,
}

impl DashengAudioProjector {
    pub fn load(
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        pool_stride: usize,
        proj_vb: VarBuilder,
        root_vb: VarBuilder,
    ) -> Result<Self> {
        let norm = LayerNorm::load(in_dim, 1e-5, proj_vb.pp("norm"))
            .context("loading audio_projector.norm")?;
        let fc1 = linear(in_dim, hidden_dim, proj_vb.pp("fc1"))
            .context("loading audio_projector.fc1")?;
        let fc2 = linear(hidden_dim, out_dim, proj_vb.pp("fc2"))
            .context("loading audio_projector.fc2")?;
        let out_scale: f32 = proj_vb
            .get((), "out_scale")
            .context("loading audio_projector.out_scale")?
            .to_dtype(DType::F32)?
            .to_scalar()?;
        let out_scale_clamped = (out_scale as f64).clamp(-0.15, 0.15);

        let aud_start_embed = root_vb
            .get((1, 1, out_dim), "aud_start_embed")
            .context("loading aud_start_embed")?
            .squeeze(0)?;
        let aud_end_embed = root_vb
            .get((1, 1, out_dim), "aud_end_embed")
            .context("loading aud_end_embed")?
            .squeeze(0)?;

        Ok(Self {
            norm,
            fc1,
            fc2,
            out_scale_clamped,
            aud_start_embed,
            aud_end_embed,
            pool_stride,
            out_dim,
        })
    }

    /// Project a single clip's Dasheng encoder sequence `[T_patches, in_dim]` into
    /// `(wrapped_prefix [vlen + 2, out_dim], raw_25hz_seq [raw_len, in_dim])`.
    pub fn project_single(
        &self,
        enc_hidden: &Tensor,
        actual_mel_frames: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (orig_n_tok, dim) = enc_hidden.dims2()?;
        let s = self.pool_stride;
        let padded = if orig_n_tok < s {
            let z = Tensor::zeros((s - orig_n_tok, dim), enc_hidden.dtype(), enc_hidden.device())?;
            Tensor::cat(&[enc_hidden.clone(), z], 0)?
        } else {
            enc_hidden.clone()
        };
        let n_tok = padded.dim(0)?;
        let n_out = n_tok.div_ceil(s);

        // Exact avg_pool1d(kernel_size=s, stride=s, ceil_mode=True)
        let pooled = if n_tok % s == 0 {
            padded.reshape((n_out, s, dim))?.mean(1)?
        } else {
            let full_chunks = n_tok / s;
            let mut parts = Vec::with_capacity(2);
            if full_chunks > 0 {
                parts.push(
                    padded
                        .narrow(0, 0, full_chunks * s)?
                        .reshape((full_chunks, s, dim))?
                        .mean(1)?,
                );
            }
            let rem = n_tok - full_chunks * s;
            parts.push(padded.narrow(0, full_chunks * s, rem)?.mean_keepdim(0)?);
            Tensor::cat(&parts, 0)?
        };

        let raw = self
            .fc2
            .forward(&self.fc1.forward(&self.norm.forward(&pooled)?)?.gelu_erf()?)?;
        let normed = layer_norm_unparam(&raw, 1e-5)?;
        let proj = (normed * self.out_scale_clamped)?;

        let step_mel = 4 * s;
        let vlen = actual_mel_frames.div_ceil(step_mel).clamp(1, n_out);
        let valid_proj = proj.narrow(0, 0, vlen)?;
        let dtype = valid_proj.dtype();
        let st = self.aud_start_embed.to_dtype(dtype)?;
        let en = self.aud_end_embed.to_dtype(dtype)?;
        let wrapped = Tensor::cat(&[st, valid_proj, en], 0)?;

        let raw_len = actual_mel_frames.div_ceil(4).clamp(1, orig_n_tok.max(1));
        let raw_seq = enc_hidden.narrow(0, 0, raw_len)?;
        Ok((wrapped, raw_seq))
    }
}
