use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{embedding, linear_no_bias, ops, rotary_emb, Embedding, Linear, Module, VarBuilder};
use std::collections::{HashMap, HashSet};

use crate::config::UltrabertConfig;
use crate::render::SequencePass;

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    ops::rms_norm(x, weight, eps)
}

struct RopeCache {
    cos: Tensor,
    sin: Tensor,
}

impl RopeCache {
    fn new(theta: f64, head_dim: usize, max_pos: usize, dtype: DType, device: &Device) -> Result<Self> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (1.0f64 / theta.powf((2 * i) as f64 / (head_dim as f64))) as f32)
            .collect();
        let mut cos_data = Vec::with_capacity(max_pos * half);
        let mut sin_data = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            let pf = p as f32;
            for &inv in &inv_freq {
                let angle = pf * inv;
                cos_data.push(angle.cos());
                sin_data.push(angle.sin());
            }
        }
        let cos = Tensor::from_vec(cos_data, (max_pos, half), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_data, (max_pos, half), device)?.to_dtype(dtype)?;
        Ok(Self { cos, sin })
    }
}

struct UltrabertLayer {
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    local_window: Option<usize>,
    rope_key: u64,
}

impl UltrabertLayer {
    fn load(cfg: &UltrabertConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();

        let input_layernorm = vb.get(h, "input_layernorm.weight")?;
        let post_attention_layernorm = vb.get(h, "post_attention_layernorm.weight")?;

        let attn_vb = vb.pp("self_attn");
        let q_proj = linear_no_bias(h, num_heads * head_dim, attn_vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(h, num_kv_heads * head_dim, attn_vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(h, num_kv_heads * head_dim, attn_vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(num_heads * head_dim, h, attn_vb.pp("o_proj"))?;

        let mlp_vb = vb.pp("mlp");
        let gate_proj = linear_no_bias(h, cfg.intermediate_size, mlp_vb.pp("gate_proj"))?;
        let up_proj = linear_no_bias(h, cfg.intermediate_size, mlp_vb.pp("up_proj"))?;
        let down_proj = linear_no_bias(cfg.intermediate_size, h, mlp_vb.pp("down_proj"))?;

        let rope_theta = cfg.rope_theta_for_layer(layer_idx);
        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            local_window: cfg.window_for_layer(layer_idx),
            rope_key: rope_theta.to_bits(),
        })
    }

    fn mlp(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.silu()?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }

    fn repeat_kv(&self, x: Tensor) -> candle_core::Result<Tensor> {
        let n_rep = self.num_heads / self.num_kv_heads;
        if n_rep == 1 {
            return Ok(x);
        }
        let (b, kv_h, s, d) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, kv_h, n_rep, s, d))?
            .reshape((b, kv_h * n_rep, s, d))
    }

    fn forward_batched(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        global_mask: Option<&Tensor>,
        local_mask: Option<&Tensor>,
        valid_lens: &[usize],
        has_padding: bool,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _h) = hidden_states.dims3()?;
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;

        let q = self
            .q_proj
            .forward(&normed)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&normed)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&normed)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rotary_emb::rope(&q, cos, sin)?;
        let k = rotary_emb::rope(&k, cos, sin)?;
        let k = self.repeat_kv(k)?;
        let v = self.repeat_kv(v)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn_out = if let Some(w) = self.local_window {
            if seq_len > 512 {
                blocked_sliding_window_attention(&q, &k, &v, w, scale, valid_lens, has_padding)?
            } else {
                dense_attention(&q, &k, &v, scale, local_mask)?
            }
        } else {
            dense_attention(&q, &k, &v, scale, global_mask)?
        };

        let attn_out = attn_out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        let attn_out = self.o_proj.forward(&attn_out)?;
        let hidden_states = (residual + attn_out)?;

        let residual = &hidden_states;
        let normed = rms_norm(&hidden_states, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let mlp_out = self.mlp(&normed)?;
        Ok((residual + mlp_out)?)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen(
        &self,
        hidden_states: &Tensor, // [total_tokens, hidden_size]
        cos_tok: &Tensor,       // [total_tokens, head_dim / 2]
        sin_tok: &Tensor,       // [total_tokens, head_dim / 2]
        cu_seqlens: &Tensor,    // [B + 1] U32
        max_seqlen: usize,
    ) -> Result<Tensor> {
        let (total_tokens, _h) = hidden_states.dims2()?;
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;

        let q = self
            .q_proj
            .forward(&normed)?
            .reshape((1, total_tokens, self.num_heads, self.head_dim))?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&normed)?
            .reshape((1, total_tokens, self.num_kv_heads, self.head_dim))?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&normed)?
            .reshape((total_tokens, self.num_kv_heads, self.head_dim))?
            .contiguous()?;

        let q = rotary_emb::rope_thd(&q, cos_tok, sin_tok)?.squeeze(0)?;
        let k = rotary_emb::rope_thd(&k, cos_tok, sin_tok)?.squeeze(0)?;

        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let attn_out = candle_flash_attn::flash_attn_varlen_windowed(
            &q,
            &k,
            &v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            scale,
            self.local_window,
            self.local_window,
        )?;
        let attn_out = attn_out.reshape((total_tokens, self.num_heads * self.head_dim))?;
        let attn_out = self.o_proj.forward(&attn_out)?;
        let hidden_states = (residual + attn_out)?;

        let residual = &hidden_states;
        let normed = rms_norm(&hidden_states, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let mlp_out = self.mlp(&normed)?;
        Ok((residual + mlp_out)?)
    }
}

fn dense_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let orig_dtype = q.dtype();
    let q_f32 = q.to_dtype(DType::F32)?;
    let k_t_f32 = k.transpose(2, 3)?.contiguous()?.to_dtype(DType::F32)?;
    let mut scores = (q_f32.matmul(&k_t_f32)? * scale)?;
    if let Some(m) = mask {
        scores = scores.broadcast_add(m)?;
    }
    let probs = ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
    probs.matmul(v)
}

fn blocked_sliding_window_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    window: usize,
    scale: f64,
    valid_lens: &[usize],
    has_padding: bool,
) -> candle_core::Result<Tensor> {
    let (b_sz, _heads, seq_len, _d) = q.dims4()?;
    let block_size = window.max(1);
    let device = q.device();
    let orig_dtype = q.dtype();
    let mut out_blocks: Vec<Tensor> = Vec::with_capacity(seq_len.div_ceil(block_size));

    let mut q_start = 0;
    while q_start < seq_len {
        let q_end = (q_start + block_size).min(seq_len);
        let q_len = q_end - q_start;
        let k_start = q_start.saturating_sub(window);
        let k_end = (q_end + window).min(seq_len);
        let k_len = k_end - k_start;

        let q_blk = q.narrow(2, q_start, q_len)?.contiguous()?.to_dtype(DType::F32)?;
        let k_blk = k
            .narrow(2, k_start, k_len)?
            .transpose(2, 3)?
            .contiguous()?
            .to_dtype(DType::F32)?;
        let v_blk = v.narrow(2, k_start, k_len)?.contiguous()?;

        let mut mask_vals = vec![0.0f32; b_sz * q_len * k_len];
        for b in 0..b_sz {
            let vlen = valid_lens[b];
            for qi in 0..q_len {
                let abs_q = q_start + qi;
                let row_off = (b * q_len + qi) * k_len;
                for ki in 0..k_len {
                    let abs_k = k_start + ki;
                    let in_window = abs_q.abs_diff(abs_k) <= window;
                    let valid_k = !has_padding || abs_k < vlen;
                    if !(in_window && valid_k) {
                        mask_vals[row_off + ki] = -1e9f32;
                    }
                }
            }
        }
        let mask_t = Tensor::from_vec(mask_vals, (b_sz, 1, q_len, k_len), device)?;
        let scores = (q_blk.matmul(&k_blk)? * scale)?.broadcast_add(&mask_t)?;
        let probs = ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
        out_blocks.push(probs.matmul(&v_blk)?);

        q_start = q_end;
    }

    Tensor::cat(&out_blocks, 2)
}

fn build_additive_mask(
    valid_lens: &[usize],
    seq_len: usize,
    window: Option<usize>,
    has_padding: bool,
    device: &Device,
) -> candle_core::Result<Option<Tensor>> {
    if window.is_none() && !has_padding {
        return Ok(None);
    }
    let b_sz = valid_lens.len();
    let mut vals = vec![0.0f32; b_sz * seq_len * seq_len];
    for (b, &vlen) in valid_lens.iter().enumerate() {
        for i in 0..seq_len {
            let row_off = (b * seq_len + i) * seq_len;
            for j in 0..seq_len {
                let in_win = match window {
                    Some(w) => i.abs_diff(j) <= w,
                    None => true,
                };
                let valid_j = !has_padding || j < vlen;
                if !(in_win && valid_j) {
                    vals[row_off + j] = -1e9f32;
                }
            }
        }
    }
    let t = Tensor::from_vec(vals, (b_sz, 1, seq_len, seq_len), device)?;
    Ok(Some(t))
}

pub struct UltrabertBackbone {
    embed_tokens: Embedding,
    layers: Vec<UltrabertLayer>,
    norm: Tensor,
    rope_caches: HashMap<u64, RopeCache>,
    rms_norm_eps: f32,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub max_pos: usize,
    pub dtype: DType,
    pub device: Device,
}

impl UltrabertBackbone {
    pub fn load(
        cfg: &UltrabertConfig,
        vb: VarBuilder,
        max_pos: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let root_vb = if vb.contains_tensor("embed_tokens.weight") {
            vb
        } else if vb.contains_tensor("backbone.embed_tokens.weight") {
            vb.pp("backbone")
        } else if vb.contains_tensor("ultrabert.embed_tokens.weight") {
            vb.pp("ultrabert")
        } else {
            vb
        };

        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, root_vb.pp("embed_tokens"))
            .context("loading embed_tokens.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(
                UltrabertLayer::load(cfg, i, root_vb.pp(format!("layers.{i}")))
                    .with_context(|| format!("loading layer {i}"))?,
            );
        }
        let norm = root_vb
            .get(cfg.hidden_size, "norm.weight")
            .context("loading final norm.weight")?;

        let mut rope_caches = HashMap::new();
        for i in 0..cfg.num_hidden_layers {
            let theta = cfg.rope_theta_for_layer(i);
            let key = theta.to_bits();
            if let std::collections::hash_map::Entry::Vacant(e) = rope_caches.entry(key) {
                e.insert(RopeCache::new(theta, cfg.head_dim(), max_pos, dtype, device)?);
            }
        }

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rope_caches,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            hidden_size: cfg.hidden_size,
            num_layers: cfg.num_hidden_layers,
            max_pos,
            dtype,
            device: device.clone(),
        })
    }

    /// Look up raw `embed_tokens` for a 1D slice of token IDs (`[L, H]` in backbone dtype).
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let t = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.embed_tokens.forward(&t)?)
    }

    /// Runs the backbone for a micro-batch of `SequencePass` items (with optional media prefixes)
    /// and returns ONLY each item's `[w_start..w_end]` sliced FP32 hidden states across `selected_indices`.
    /// This is mathematically identical to mixing the full sequence because `LayerScalarMix`
    /// is strictly token-wise and `AttentiveSpanPool` only reads tokens inside `q_span`/`o_spans`.
    pub fn forward_tapped_spans(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
        pad_id: u32,
    ) -> Result<Vec<(usize, Vec<Tensor>)>> {
        if passes.is_empty() {
            return Ok(Vec::new());
        }

        #[cfg(feature = "flash-attn")]
        if self.device.is_cuda() && matches!(self.dtype, DType::BF16 | DType::F16) {
            return self.forward_varlen_tapped_spans(passes, selected_indices);
        }

        self.forward_batched_tapped_spans(passes, selected_indices, pad_id)
    }

    /// Runs the backbone and returns each sequence's unpadded final RMSNormed `last_hidden_state` (`[seq_len, H]` FP32).
    /// Used by `q_only` fusion passes and `SpatialBoxHead` grounding.
    pub fn forward_last_hidden(
        &self,
        token_ids_batch: &[&[u32]],
        prefixes: Option<&[Option<&Tensor>]>,
        pad_id: u32,
    ) -> Result<Vec<Tensor>> {
        if token_ids_batch.is_empty() {
            return Ok(Vec::new());
        }

        #[cfg(feature = "flash-attn")]
        if self.device.is_cuda() && matches!(self.dtype, DType::BF16 | DType::F16) {
            return self.forward_varlen_last_hidden(token_ids_batch, prefixes);
        }

        let b_sz = token_ids_batch.len();
        let has_media = prefixes
            .map(|ps| ps.iter().any(|p| p.is_some()))
            .unwrap_or(false);
        let mut valid_lens = Vec::with_capacity(b_sz);
        let mut max_len = 1usize;
        for (b, ids) in token_ids_batch.iter().enumerate() {
            let m_len = prefixes
                .and_then(|ps| ps.get(b).and_then(|opt| opt.as_ref()))
                .map(|t| t.dim(0).unwrap_or(0))
                .unwrap_or(0);
            let total = m_len + ids.len();
            valid_lens.push(total);
            max_len = max_len.max(total);
        }
        if max_len > self.max_pos {
            anyhow::bail!(
                "Sequence length {max_len} exceeds precomputed RoPE cache max_pos={}",
                self.max_pos
            );
        }
        let has_padding = valid_lens.iter().any(|&l| l < max_len);

        let mut hidden = if !has_media {
            let mut flat_ids = Vec::with_capacity(b_sz * max_len);
            for ids in token_ids_batch {
                flat_ids.extend_from_slice(ids);
                if ids.len() < max_len {
                    flat_ids.resize(flat_ids.len() + (max_len - ids.len()), pad_id);
                }
            }
            let input_ids = Tensor::from_vec(flat_ids, (b_sz, max_len), &self.device)?;
            self.embed_tokens.forward(&input_ids)?
        } else {
            let pad_emb = self
                .embed_tokens
                .forward(&Tensor::from_vec(vec![pad_id], 1, &self.device)?)?; // [1, H]
            let mut rows = Vec::with_capacity(b_sz);
            for (b, ids) in token_ids_batch.iter().enumerate() {
                let mut parts: Vec<Tensor> = Vec::with_capacity(3);
                if let Some(pref) = prefixes.and_then(|ps| ps.get(b).copied().flatten()) {
                    if pref.dim(0)? > 0 {
                        parts.push(pref.to_dtype(self.dtype)?);
                    }
                }
                if !ids.is_empty() {
                    parts.push(self.embed_ids(ids)?);
                }
                let rem = max_len.saturating_sub(valid_lens[b]);
                if rem > 0 {
                    parts.push(pad_emb.broadcast_as((rem, self.hidden_size))?.contiguous()?);
                }
                rows.push(Tensor::cat(&parts, 0)?);
            }
            Tensor::stack(&rows, 0)?
        };

        let global_mask =
            build_additive_mask(&valid_lens, max_len, None, has_padding, &self.device)?;
        let mut local_masks: HashMap<usize, Option<Tensor>> = HashMap::new();
        if max_len <= 512 {
            for layer in &self.layers {
                if let Some(w) = layer.local_window {
                    if let std::collections::hash_map::Entry::Vacant(e) = local_masks.entry(w) {
                        e.insert(build_additive_mask(
                            &valid_lens,
                            max_len,
                            Some(w),
                            has_padding,
                            &self.device,
                        )?);
                    }
                }
            }
        }

        let mut rope_slices: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            let cos = cache.cos.narrow(0, 0, max_len)?.contiguous()?;
            let sin = cache.sin.narrow(0, 0, max_len)?.contiguous()?;
            rope_slices.insert(key, (cos, sin));
        }

        for layer in &self.layers {
            let (cos, sin) = &rope_slices[&layer.rope_key];
            let l_mask = layer
                .local_window
                .and_then(|w| local_masks.get(&w).and_then(|opt| opt.as_ref()));
            hidden = layer.forward_batched(
                &hidden,
                cos,
                sin,
                global_mask.as_ref(),
                l_mask,
                &valid_lens,
                has_padding,
            )?;
        }

        let last_hidden = rms_norm(&hidden, &self.norm, self.rms_norm_eps)?;
        let mut out = Vec::with_capacity(b_sz);
        for (b, &vlen) in valid_lens.iter().enumerate() {
            out.push(
                last_hidden
                    .i(b)?
                    .narrow(0, 0, vlen)?
                    .to_dtype(DType::F32)?,
            );
        }
        Ok(out)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen_last_hidden(
        &self,
        token_ids_batch: &[&[u32]],
        prefixes: Option<&[Option<&Tensor>]>,
    ) -> Result<Vec<Tensor>> {
        let b_sz = token_ids_batch.len();
        let mut emb_parts: Vec<Tensor> = Vec::with_capacity(b_sz * 2);
        let mut flat_pos: Vec<u32> = Vec::new();
        let mut cu_seqlens_vec: Vec<u32> = Vec::with_capacity(b_sz + 1);
        cu_seqlens_vec.push(0);
        let mut max_seqlen = 0usize;
        let mut total_tokens = 0usize;

        for (b, ids) in token_ids_batch.iter().enumerate() {
            let m_len = if let Some(pref) = prefixes.and_then(|ps| ps.get(b).copied().flatten()) {
                let ml = pref.dim(0)?;
                if ml > 0 {
                    emb_parts.push(pref.to_dtype(self.dtype)?);
                }
                ml
            } else {
                0
            };
            if !ids.is_empty() {
                emb_parts.push(self.embed_ids(ids)?);
            }
            let len = m_len + ids.len();
            if len > self.max_pos {
                anyhow::bail!(
                    "Sequence length {len} exceeds precomputed RoPE cache max_pos={}",
                    self.max_pos
                );
            }
            max_seqlen = max_seqlen.max(len);
            for pos in 0..len {
                flat_pos.push(pos as u32);
            }
            total_tokens += len;
            cu_seqlens_vec.push(total_tokens as u32);
        }

        let pos_ids = Tensor::from_vec(flat_pos, total_tokens, &self.device)?;
        let cu_seqlens = Tensor::from_vec(cu_seqlens_vec.clone(), b_sz + 1, &self.device)?;
        let mut hidden = Tensor::cat(&emb_parts, 0)?;

        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            let cos_t = cache.cos.index_select(&pos_ids, 0)?.contiguous()?;
            let sin_t = cache.sin.index_select(&pos_ids, 0)?.contiguous()?;
            rope_tok.insert(key, (cos_t, sin_t));
        }

        for layer in &self.layers {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            hidden = layer.forward_varlen(&hidden, cos_t, sin_t, &cu_seqlens, max_seqlen)?;
        }

        let last_hidden = rms_norm(&hidden, &self.norm, self.rms_norm_eps)?;
        let mut out = Vec::with_capacity(b_sz);
        for b in 0..b_sz {
            let s = cu_seqlens_vec[b] as usize;
            let e = cu_seqlens_vec[b + 1] as usize;
            out.push(last_hidden.narrow(0, s, e - s)?.to_dtype(DType::F32)?);
        }
        Ok(out)
    }

    fn forward_batched_tapped_spans(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
        pad_id: u32,
    ) -> Result<Vec<(usize, Vec<Tensor>)>> {
        let b_sz = passes.len();
        let has_media = passes
            .iter()
            .any(|p| p.media.as_ref().and_then(|m| m.prefix.as_ref()).is_some());
        let max_len = passes
            .iter()
            .map(|p| p.prefix_len() + p.input_ids.len())
            .max()
            .unwrap_or(1)
            .max(1);
        if max_len > self.max_pos {
            anyhow::bail!(
                "Sequence length {max_len} exceeds precomputed RoPE cache max_pos={}",
                self.max_pos
            );
        }

        let mut valid_lens = Vec::with_capacity(b_sz);
        let mut has_padding = false;
        let mut hidden = if !has_media {
            let mut flat_ids = Vec::with_capacity(b_sz * max_len);
            for p in passes {
                let ulen = p.unpadded_len.min(max_len);
                if ulen < max_len {
                    has_padding = true;
                }
                valid_lens.push(ulen);
                flat_ids.extend_from_slice(&p.input_ids);
                if p.input_ids.len() < max_len {
                    flat_ids.resize(flat_ids.len() + (max_len - p.input_ids.len()), pad_id);
                }
            }
            let input_ids = Tensor::from_vec(flat_ids, (b_sz, max_len), &self.device)?;
            self.embed_tokens.forward(&input_ids)?
        } else {
            let pad_emb = self
                .embed_tokens
                .forward(&Tensor::from_vec(vec![pad_id], 1, &self.device)?)?; // [1, H]
            let mut rows = Vec::with_capacity(b_sz);
            for p in passes {
                let m_len = p.prefix_len();
                let total_u = (m_len + p.unpadded_len).min(max_len);
                if total_u < max_len {
                    has_padding = true;
                }
                valid_lens.push(total_u);
                let mut parts: Vec<Tensor> = Vec::with_capacity(3);
                if let Some(pref) = p.media.as_ref().and_then(|m| m.prefix.as_ref()) {
                    if m_len > 0 {
                        parts.push(pref.to_dtype(self.dtype)?);
                    }
                }
                if !p.input_ids.is_empty() {
                    parts.push(self.embed_ids(&p.input_ids)?);
                }
                let rem = max_len.saturating_sub(m_len + p.input_ids.len());
                if rem > 0 {
                    parts.push(pad_emb.broadcast_as((rem, self.hidden_size))?.contiguous()?);
                }
                rows.push(Tensor::cat(&parts, 0)?);
            }
            Tensor::stack(&rows, 0)?
        };

        let global_mask = build_additive_mask(&valid_lens, max_len, None, has_padding, &self.device)?;
        let mut local_masks: HashMap<usize, Option<Tensor>> = HashMap::new();
        if max_len <= 512 {
            for layer in &self.layers {
                if let Some(w) = layer.local_window {
                    if let std::collections::hash_map::Entry::Vacant(e) = local_masks.entry(w) {
                        e.insert(build_additive_mask(
                            &valid_lens,
                            max_len,
                            Some(w),
                            has_padding,
                            &self.device,
                        )?);
                    }
                }
            }
        }

        let mut rope_slices: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            let cos = cache.cos.narrow(0, 0, max_len)?.contiguous()?;
            let sin = cache.sin.narrow(0, 0, max_len)?.contiguous()?;
            rope_slices.insert(key, (cos, sin));
        }

        let wanted: HashSet<usize> = selected_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(selected_indices.len());
        let last_idx = self.num_layers.saturating_sub(1);

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.rope_key];
            let l_mask = layer
                .local_window
                .and_then(|w| local_masks.get(&w).and_then(|opt| opt.as_ref()));
            hidden = layer.forward_batched(
                &hidden,
                cos,
                sin,
                global_mask.as_ref(),
                l_mask,
                &valid_lens,
                has_padding,
            )?;
            if i < last_idx && wanted.contains(&i) {
                captured.insert(i, hidden.clone());
            }
        }

        let last_hidden = rms_norm(&hidden, &self.norm, self.rms_norm_eps)?;
        if wanted.contains(&last_idx) {
            captured.insert(last_idx, last_hidden);
        }

        let mut per_item = Vec::with_capacity(b_sz);
        for (b, pass) in passes.iter().enumerate() {
            let (w_start, w_end) = pass.qo_window();
            let w_len = w_end.saturating_sub(w_start);
            let mut taps = Vec::with_capacity(selected_indices.len());
            for &idx in selected_indices {
                let h_b = captured[&idx].i(b)?;
                let sliced = if w_len > 0 {
                    h_b.narrow(0, w_start, w_len)?.to_dtype(DType::F32)?
                } else {
                    Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
                };
                taps.push(sliced);
            }
            per_item.push((w_start, taps));
        }
        Ok(per_item)
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen_tapped_spans(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
    ) -> Result<Vec<(usize, Vec<Tensor>)>> {
        let b_sz = passes.len();
        let has_media = passes
            .iter()
            .any(|p| p.media.as_ref().and_then(|m| m.prefix.as_ref()).is_some());
        let mut flat_pos: Vec<u32> = Vec::new();
        let mut cu_seqlens_vec: Vec<u32> = Vec::with_capacity(b_sz + 1);
        cu_seqlens_vec.push(0);
        let mut max_seqlen = 0usize;

        let mut hidden = if !has_media {
            let mut flat_ids: Vec<u32> = Vec::new();
            for p in passes {
                let len = p.unpadded_len;
                if len > self.max_pos {
                    anyhow::bail!(
                        "Sequence length {len} exceeds precomputed RoPE cache max_pos={}",
                        self.max_pos
                    );
                }
                max_seqlen = max_seqlen.max(len);
                flat_ids.extend_from_slice(&p.input_ids[..len]);
                for pos in 0..len {
                    flat_pos.push(pos as u32);
                }
                cu_seqlens_vec.push(flat_ids.len() as u32);
            }
            let total_tokens = flat_ids.len();
            let input_ids = Tensor::from_vec(flat_ids, total_tokens, &self.device)?;
            self.embed_tokens.forward(&input_ids)?
        } else {
            let mut emb_parts: Vec<Tensor> = Vec::with_capacity(b_sz * 2);
            let mut total_tokens = 0usize;
            for p in passes {
                let m_len = p.prefix_len();
                let len = m_len + p.unpadded_len;
                if len > self.max_pos {
                    anyhow::bail!(
                        "Sequence length {len} exceeds precomputed RoPE cache max_pos={}",
                        self.max_pos
                    );
                }
                max_seqlen = max_seqlen.max(len);
                if let Some(pref) = p.media.as_ref().and_then(|m| m.prefix.as_ref()) {
                    if m_len > 0 {
                        emb_parts.push(pref.to_dtype(self.dtype)?);
                    }
                }
                if p.unpadded_len > 0 {
                    emb_parts.push(self.embed_ids(&p.input_ids[..p.unpadded_len])?);
                }
                for pos in 0..len {
                    flat_pos.push(pos as u32);
                }
                total_tokens += len;
                cu_seqlens_vec.push(total_tokens as u32);
            }
            Tensor::cat(&emb_parts, 0)?
        };

        let total_tokens = flat_pos.len();
        let pos_ids = Tensor::from_vec(flat_pos, total_tokens, &self.device)?;
        let cu_seqlens = Tensor::from_vec(cu_seqlens_vec.clone(), b_sz + 1, &self.device)?;

        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            let cos_t = cache.cos.index_select(&pos_ids, 0)?.contiguous()?;
            let sin_t = cache.sin.index_select(&pos_ids, 0)?.contiguous()?;
            rope_tok.insert(key, (cos_t, sin_t));
        }

        let wanted: HashSet<usize> = selected_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(selected_indices.len());
        let last_idx = self.num_layers.saturating_sub(1);

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            hidden = layer.forward_varlen(&hidden, cos_t, sin_t, &cu_seqlens, max_seqlen)?;
            if i < last_idx && wanted.contains(&i) {
                captured.insert(i, hidden.clone());
            }
        }

        let last_hidden = rms_norm(&hidden, &self.norm, self.rms_norm_eps)?;
        if wanted.contains(&last_idx) {
            captured.insert(last_idx, last_hidden);
        }

        let mut per_item = Vec::with_capacity(b_sz);
        for (b, pass) in passes.iter().enumerate() {
            let seq_offset = cu_seqlens_vec[b] as usize;
            let (w_start, w_end) = pass.qo_window();
            let w_len = w_end.saturating_sub(w_start);
            let mut taps = Vec::with_capacity(selected_indices.len());
            for &idx in selected_indices {
                let sliced = if w_len > 0 {
                    captured[&idx]
                        .narrow(0, seq_offset + w_start, w_len)?
                        .to_dtype(DType::F32)?
                } else {
                    Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
                };
                taps.push(sliced);
            }
            per_item.push((w_start, taps));
        }
        Ok(per_item)
    }
}
