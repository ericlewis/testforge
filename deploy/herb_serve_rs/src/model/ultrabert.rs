use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{embedding, linear_no_bias, ops, rotary_emb, Embedding, Module, VarBuilder};
use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use crate::config::UltrabertConfig;
use crate::model::nn_ops::key_pad_to_additive_mask;
use crate::model::span_head::{SpanAdapterWeights, TaskLoRALinear};
use crate::render::SequencePass;

/// Packed `[total_qo_tokens, hidden_size]` FP32 taps across all items in a micro-batch.
/// Allows `LayerScalarMix` and `AttentiveSpanPool` to run in O(n_taps) batched CUDA kernels
/// instead of O(batch_size * (n_taps + num_options)) serial launches.
pub struct PackedTappedSpans {
    pub layer_taps: Vec<Tensor>,
    /// Per-item `(packed_token_offset, qo_window_start, qo_window_len)`.
    pub item_windows: Vec<(usize, usize, usize)>,
    pub total_qo_tokens: usize,
}

const DENSE_WINDOW_SEQ_LIMIT: usize = 512;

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
    q_proj: TaskLoRALinear,
    k_proj: TaskLoRALinear,
    v_proj: TaskLoRALinear,
    o_proj: TaskLoRALinear,
    gate_proj: TaskLoRALinear,
    up_proj: TaskLoRALinear,
    down_proj: TaskLoRALinear,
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
        let q_proj = TaskLoRALinear::new(linear_no_bias(
            h,
            num_heads * head_dim,
            attn_vb.pp("q_proj"),
        )?);
        let k_proj = TaskLoRALinear::new(linear_no_bias(
            h,
            num_kv_heads * head_dim,
            attn_vb.pp("k_proj"),
        )?);
        let v_proj = TaskLoRALinear::new(linear_no_bias(
            h,
            num_kv_heads * head_dim,
            attn_vb.pp("v_proj"),
        )?);
        let o_proj = TaskLoRALinear::new(linear_no_bias(
            num_heads * head_dim,
            h,
            attn_vb.pp("o_proj"),
        )?);

        let mlp_vb = vb.pp("mlp");
        let gate_proj = TaskLoRALinear::new(linear_no_bias(
            h,
            cfg.intermediate_size,
            mlp_vb.pp("gate_proj"),
        )?);
        let up_proj = TaskLoRALinear::new(linear_no_bias(
            h,
            cfg.intermediate_size,
            mlp_vb.pp("up_proj"),
        )?);
        let down_proj = TaskLoRALinear::new(linear_no_bias(
            cfg.intermediate_size,
            h,
            mlp_vb.pp("down_proj"),
        )?);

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

    fn mlp(&self, x: &Tensor, adapter_name: Option<&str>) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x, adapter_name)?.silu()?;
        let up = self.up_proj.forward(x, adapter_name)?;
        self.down_proj.forward(&(gate * up)?, adapter_name)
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
        pad_mask: Option<&Tensor>,
        band_mask: Option<&Tensor>,
        adapter_name: Option<&str>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _h) = hidden_states.dims3()?;
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;

        let q = self
            .q_proj
            .forward(&normed, adapter_name)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&normed, adapter_name)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&normed, adapter_name)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rotary_emb::rope(&q, cos, sin)?;
        let k = rotary_emb::rope(&k, cos, sin)?;
        let k = self.repeat_kv(k)?;
        let v = self.repeat_kv(v)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn_out = if let Some(w) = self.local_window {
            if seq_len > DENSE_WINDOW_SEQ_LIMIT {
                if let Some(canon_band) = band_mask {
                    blocked_sliding_window_attention(&q, &k, &v, w, scale, canon_band, pad_mask)?
                } else {
                    dense_attention(&q, &k, &v, scale, None, pad_mask)?
                }
            } else {
                dense_attention(&q, &k, &v, scale, band_mask, pad_mask)?
            }
        } else {
            dense_attention(&q, &k, &v, scale, None, pad_mask)?
        };

        let attn_out = attn_out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        let attn_out = self.o_proj.forward(&attn_out, adapter_name)?;
        let hidden_states = (residual + attn_out)?;

        let residual = &hidden_states;
        let normed = rms_norm(&hidden_states, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let mlp_out = self.mlp(&normed, adapter_name)?;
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
        adapter_name: Option<&str>,
    ) -> Result<Tensor> {
        let (total_tokens, _h) = hidden_states.dims2()?;
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;

        let q = self
            .q_proj
            .forward(&normed, adapter_name)?
            .reshape((1, total_tokens, self.num_heads, self.head_dim))?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&normed, adapter_name)?
            .reshape((1, total_tokens, self.num_kv_heads, self.head_dim))?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&normed, adapter_name)?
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
        let attn_out = self.o_proj.forward(&attn_out, adapter_name)?;
        let hidden_states = (residual + attn_out)?;

        let residual = &hidden_states;
        let normed = rms_norm(&hidden_states, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let mlp_out = self.mlp(&normed, adapter_name)?;
        Ok((residual + mlp_out)?)
    }
}

fn dense_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    band_mask: Option<&Tensor>,
    pad_mask: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let orig_dtype = q.dtype();
    let mut scores = {
        let k_t = k.transpose(2, 3)?.contiguous()?;
        if orig_dtype == DType::F16 {
            // Pre-scale Q before FP16 matmul so pre-scale dot products >65504 cannot overflow to inf/NaN.
            let q_scaled = (q.contiguous()? * scale)?;
            q_scaled.matmul(&k_t)?.to_dtype(DType::F32)?
        } else {
            let raw = q.contiguous()?.matmul(&k_t)?;
            (raw.to_dtype(DType::F32)? * scale)?
        }
    };
    if let Some(m) = band_mask {
        scores = scores.broadcast_add(m)?;
    }
    if let Some(m) = pad_mask {
        scores = scores.broadcast_add(m)?;
    }
    let probs = {
        let probs_f32 = ops::softmax_last_dim(&scores)?;
        drop(scores);
        probs_f32.to_dtype(orig_dtype)?
    };
    probs.matmul(&v.contiguous()?)
}

fn blocked_sliding_window_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    window: usize,
    scale: f64,
    canon_band: &Tensor,
    pad_mask: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let (_b_sz, _heads, seq_len, _d) = q.dims4()?;
    let block_size = window.max(1);
    let orig_dtype = q.dtype();
    let q_prescaled = if orig_dtype == DType::F16 {
        Some((q.contiguous()? * scale)?)
    } else {
        None
    };
    let mut out_blocks: Vec<Tensor> = Vec::with_capacity(seq_len.div_ceil(block_size));

    let mut q_start = 0;
    while q_start < seq_len {
        let q_end = (q_start + block_size).min(seq_len);
        let q_len = q_end - q_start;
        let k_start = q_start.saturating_sub(window);
        let k_end = (q_end + window).min(seq_len);
        let k_len = k_end - k_start;

        let mut scores = {
            let k_blk = k.narrow(2, k_start, k_len)?.transpose(2, 3)?.contiguous()?;
            if let Some(ref qs) = q_prescaled {
                let q_blk = qs.narrow(2, q_start, q_len)?.contiguous()?;
                q_blk.matmul(&k_blk)?.to_dtype(DType::F32)?
            } else {
                let q_blk = q.narrow(2, q_start, q_len)?.contiguous()?;
                (q_blk.matmul(&k_blk)?.to_dtype(DType::F32)? * scale)?
            }
        };

        let k_canon_start = block_size - (q_start - k_start);
        let band_blk = canon_band
            .narrow(2, 0, q_len)?
            .narrow(3, k_canon_start, k_len)?;
        scores = scores.broadcast_add(&band_blk)?;
        if let Some(pm) = pad_mask {
            let pad_blk = pm.narrow(3, k_start, k_len)?;
            scores = scores.broadcast_add(&pad_blk)?;
        }

        let probs = {
            let probs_f32 = ops::softmax_last_dim(&scores)?;
            drop(scores);
            probs_f32.to_dtype(orig_dtype)?
        };
        let v_blk = v.narrow(2, k_start, k_len)?.contiguous()?;
        out_blocks.push(probs.matmul(&v_blk)?);

        q_start = q_end;
    }

    Tensor::cat(&out_blocks, 2)
}

fn build_band_mask_gpu(
    q_start: usize,
    q_len: usize,
    k_start: usize,
    k_len: usize,
    window: usize,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let q_idx = Tensor::arange(q_start as f32, (q_start + q_len) as f32, device)?
        .reshape((1, 1, q_len, 1))?;
    let k_idx = Tensor::arange(k_start as f32, (k_start + k_len) as f32, device)?
        .reshape((1, 1, 1, k_len))?;
    let valid = q_idx
        .broadcast_sub(&k_idx)?
        .abs()?
        .le(window as f32)?
        .to_dtype(DType::F32)?;
    valid.affine(1e9_f64, -1e9_f64)
}

pub struct UltrabertBackbone {
    embed_tokens: Embedding,
    layers: Vec<UltrabertLayer>,
    norm: Tensor,
    rope_caches: HashMap<u64, RopeCache>,
    dense_band_masks: RwLock<HashMap<usize, Tensor>>,
    blocked_band_masks: RwLock<HashMap<usize, Tensor>>,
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
            dense_band_masks: RwLock::new(HashMap::new()),
            blocked_band_masks: RwLock::new(HashMap::new()),
            rms_norm_eps: cfg.rms_norm_eps as f32,
            hidden_size: cfg.hidden_size,
            num_layers: cfg.num_hidden_layers,
            max_pos,
            dtype,
            device: device.clone(),
        })
    }

    fn dense_band_mask(&self, window: usize, seq_len: usize) -> Result<Option<Tensor>> {
        if window + 1 >= seq_len {
            return Ok(None);
        }
        if let Ok(cache) = self.dense_band_masks.read() {
            if let Some(full) = cache.get(&window) {
                return Ok(Some(full.narrow(2, 0, seq_len)?.narrow(3, 0, seq_len)?));
            }
        }
        let full = build_band_mask_gpu(
            0,
            DENSE_WINDOW_SEQ_LIMIT,
            0,
            DENSE_WINDOW_SEQ_LIMIT,
            window,
            &self.device,
        )?;
        if let Ok(mut cache) = self.dense_band_masks.write() {
            cache.insert(window, full.clone());
        }
        Ok(Some(full.narrow(2, 0, seq_len)?.narrow(3, 0, seq_len)?))
    }

    fn blocked_band_mask(&self, window: usize) -> Result<Tensor> {
        if let Ok(cache) = self.blocked_band_masks.read() {
            if let Some(cached) = cache.get(&window) {
                return Ok(cached.clone());
            }
        }
        let block_size = window.max(1);
        let canon = build_band_mask_gpu(
            block_size,
            block_size,
            0,
            3 * block_size,
            window,
            &self.device,
        )?;
        if let Ok(mut cache) = self.blocked_band_masks.write() {
            cache.insert(window, canon.clone());
        }
        Ok(canon)
    }

    fn prepare_batched_context(
        &self,
        valid_lens: &[usize],
        max_len: usize,
    ) -> Result<(Option<Tensor>, HashMap<usize, Tensor>, HashMap<u64, (Tensor, Tensor)>)> {
        let pad_mask = key_pad_to_additive_mask(valid_lens, max_len, &self.device)?;
        let mut band_masks: HashMap<usize, Tensor> = HashMap::new();
        for layer in &self.layers {
            if let Some(w) = layer.local_window {
                if let std::collections::hash_map::Entry::Vacant(e) = band_masks.entry(w) {
                    if max_len > DENSE_WINDOW_SEQ_LIMIT {
                        e.insert(self.blocked_band_mask(w)?);
                    } else if let Some(m) = self.dense_band_mask(w, max_len)? {
                        e.insert(m);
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
        Ok((pad_mask, band_masks, rope_slices))
    }

    /// Attach a mode-scoped [`SpanAdapterWeights`] onto the 7 linear projections of each matching layer.
    pub fn attach_span_adapter(&mut self, weights: &SpanAdapterWeights) -> Result<()> {
        for (mpath, pair) in &weights.lora_layers {
            let trimmed = mpath
                .strip_prefix("backbone.")
                .or_else(|| mpath.strip_prefix("ultrabert."))
                .unwrap_or(mpath.as_str());
            let Some(rest) = trimmed.strip_prefix("layers.") else {
                bail!("Unexpected LoRA module path '{mpath}' in span adapter '{}'", weights.mode);
            };
            let Some((idx_str, proj)) = rest.split_once('.') else {
                bail!("Malformed LoRA module path '{mpath}' in span adapter '{}'", weights.mode);
            };
            let layer_idx: usize = idx_str
                .parse()
                .with_context(|| format!("Invalid layer index in '{mpath}'"))?;
            let layer = self
                .layers
                .get_mut(layer_idx)
                .with_context(|| format!("Layer index {layer_idx} out of bounds for '{mpath}'"))?;
            match proj {
                "self_attn.q_proj" => layer.q_proj.insert_adapter(&weights.mode, pair.clone()),
                "self_attn.k_proj" => layer.k_proj.insert_adapter(&weights.mode, pair.clone()),
                "self_attn.v_proj" => layer.v_proj.insert_adapter(&weights.mode, pair.clone()),
                "self_attn.o_proj" => layer.o_proj.insert_adapter(&weights.mode, pair.clone()),
                "mlp.gate_proj" => layer.gate_proj.insert_adapter(&weights.mode, pair.clone()),
                "mlp.up_proj" => layer.up_proj.insert_adapter(&weights.mode, pair.clone()),
                "mlp.down_proj" => layer.down_proj.insert_adapter(&weights.mode, pair.clone()),
                _ => bail!(
                    "Unsupported LoRA target '{proj}' in span adapter '{}'",
                    weights.mode
                ),
            }
        }
        Ok(())
    }

    /// Look up raw `embed_tokens` for a 1D slice of token IDs (`[L, H]` in backbone dtype).
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let t = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.embed_tokens.forward(&t)?)
    }

    /// Runs the backbone for a micro-batch of `SequencePass` items and returns a single
    /// packed `[total_qo_tokens, hidden_size]` FP32 tensor per tapped layer (only `selected_indices.len()`
    /// gather/cast kernels regardless of batch size `B`).
    pub fn forward_tapped_spans_packed(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
        pad_id: u32,
    ) -> Result<PackedTappedSpans> {
        if passes.is_empty() {
            return Ok(PackedTappedSpans {
                layer_taps: Vec::new(),
                item_windows: Vec::new(),
                total_qo_tokens: 0,
            });
        }

        let adapter = passes[0].adapter.as_deref();
        if passes.iter().any(|p| p.adapter.as_deref() != adapter) {
            bail!("Mixed adapters in forward_tapped_spans_packed; group passes by adapter first");
        }

        #[cfg(feature = "flash-attn")]
        if self.device.is_cuda() && matches!(self.dtype, DType::BF16 | DType::F16) {
            return self.forward_varlen_tapped_spans_packed(passes, selected_indices, adapter);
        }

        self.forward_batched_tapped_spans_packed(passes, selected_indices, pad_id, adapter)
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
        let packed = self.forward_tapped_spans_packed(passes, selected_indices, pad_id)?;
        let mut per_item = Vec::with_capacity(passes.len());
        for &(offset, w_start, w_len) in &packed.item_windows {
            let mut taps = Vec::with_capacity(packed.layer_taps.len());
            for layer_t in &packed.layer_taps {
                let sliced = if w_len > 0 {
                    layer_t.narrow(0, offset, w_len)?
                } else {
                    Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
                };
                taps.push(sliced);
            }
            per_item.push((w_start, taps));
        }
        Ok(per_item)
    }

    /// Runs the backbone and returns each sequence's unpadded final RMSNormed `last_hidden_state` (`[seq_len, H]` FP32).
    /// Used by `q_only` fusion passes and `SpatialBoxHead` grounding.
    pub fn forward_last_hidden(
        &self,
        token_ids_batch: &[&[u32]],
        prefixes: Option<&[Option<&Tensor>]>,
        pad_id: u32,
    ) -> Result<Vec<Tensor>> {
        self.forward_last_hidden_with_adapter(token_ids_batch, prefixes, pad_id, None)
    }

    /// Runs the full-bidirectional backbone with an optional gated task LoRA adapter (`adapter_name`).
    pub fn forward_last_hidden_with_adapter(
        &self,
        token_ids_batch: &[&[u32]],
        prefixes: Option<&[Option<&Tensor>]>,
        pad_id: u32,
        adapter_name: Option<&str>,
    ) -> Result<Vec<Tensor>> {
        if token_ids_batch.is_empty() {
            return Ok(Vec::new());
        }

        #[cfg(feature = "flash-attn")]
        if self.device.is_cuda() && matches!(self.dtype, DType::BF16 | DType::F16) {
            return self.forward_varlen_last_hidden(token_ids_batch, prefixes, adapter_name);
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

        let (pad_mask, band_masks, rope_slices) =
            self.prepare_batched_context(&valid_lens, max_len)?;

        for layer in &self.layers {
            let (cos, sin) = &rope_slices[&layer.rope_key];
            let b_mask = layer.local_window.and_then(|w| band_masks.get(&w));
            hidden = layer.forward_batched(
                &hidden,
                cos,
                sin,
                pad_mask.as_ref(),
                b_mask,
                adapter_name,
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
        adapter_name: Option<&str>,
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

        let cu_seqlens = Tensor::from_vec(cu_seqlens_vec.clone(), b_sz + 1, &self.device)?;
        let mut hidden = Tensor::cat(&emb_parts, 0)?;

        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        if b_sz == 1 {
            for (&key, cache) in &self.rope_caches {
                let cos_t = cache.cos.narrow(0, 0, total_tokens)?.contiguous()?;
                let sin_t = cache.sin.narrow(0, 0, total_tokens)?.contiguous()?;
                rope_tok.insert(key, (cos_t, sin_t));
            }
        } else {
            let pos_ids = Tensor::from_vec(flat_pos, total_tokens, &self.device)?;
            for (&key, cache) in &self.rope_caches {
                let cos_t = cache.cos.index_select(&pos_ids, 0)?.contiguous()?;
                let sin_t = cache.sin.index_select(&pos_ids, 0)?.contiguous()?;
                rope_tok.insert(key, (cos_t, sin_t));
            }
        }

        for layer in &self.layers {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            hidden = layer.forward_varlen(
                &hidden,
                cos_t,
                sin_t,
                &cu_seqlens,
                max_seqlen,
                adapter_name,
            )?;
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

    fn forward_batched_tapped_spans_packed(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
        pad_id: u32,
        adapter_name: Option<&str>,
    ) -> Result<PackedTappedSpans> {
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
        let mut hidden = if !has_media {
            let mut flat_ids = Vec::with_capacity(b_sz * max_len);
            for p in passes {
                let ulen = p.unpadded_len.min(max_len);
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

        let (pad_mask, band_masks, rope_slices) =
            self.prepare_batched_context(&valid_lens, max_len)?;

        // Compute window token indices ONCE up front so each tapped layer immediately gathers
        // only [total_qo_tokens, D] instead of retaining full [b_sz, max_len, D] activations.
        let mut qo_indices: Vec<u32> = Vec::new();
        let mut item_windows: Vec<(usize, usize, usize)> = Vec::with_capacity(b_sz);
        for (b, pass) in passes.iter().enumerate() {
            let (w_start, w_end) = pass.qo_window();
            let w_len = w_end.saturating_sub(w_start);
            let packed_off = qo_indices.len();
            let row_base = b * max_len + w_start;
            for t in 0..w_len {
                qo_indices.push((row_base + t) as u32);
            }
            item_windows.push((packed_off, w_start, w_len));
        }

        let total_qo_tokens = qo_indices.len();
        let qo_idx_t = if total_qo_tokens > 0 {
            Some(Tensor::from_vec(qo_indices, total_qo_tokens, &self.device)?)
        } else {
            None
        };

        let wanted: HashSet<usize> = selected_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(selected_indices.len());
        let last_idx = self.num_layers.saturating_sub(1);

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.rope_key];
            let b_mask = layer.local_window.and_then(|w| band_masks.get(&w));
            hidden = layer.forward_batched(&hidden, cos, sin, pad_mask.as_ref(), b_mask, adapter_name)?;
            if i < last_idx && wanted.contains(&i) {
                let tap = match &qo_idx_t {
                    Some(idx_t) => hidden
                        .reshape((b_sz * max_len, self.hidden_size))?
                        .index_select(idx_t, 0)?
                        .to_dtype(DType::F32)?,
                    None => Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?,
                };
                captured.insert(i, tap);
            }
        }
        drop((pad_mask, band_masks, rope_slices));

        if wanted.contains(&last_idx) {
            let tap = match &qo_idx_t {
                Some(idx_t) => {
                    let gathered_last = hidden
                        .reshape((b_sz * max_len, self.hidden_size))?
                        .index_select(idx_t, 0)?;
                    rms_norm(&gathered_last, &self.norm, self.rms_norm_eps)?
                        .to_dtype(DType::F32)?
                }
                None => Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?,
            };
            captured.insert(last_idx, tap);
        }
        drop(hidden);

        let mut layer_taps = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            layer_taps.push(captured[&idx].clone());
        }
        Ok(PackedTappedSpans {
            layer_taps,
            item_windows,
            total_qo_tokens,
        })
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen_tapped_spans_packed(
        &self,
        passes: &[SequencePass],
        selected_indices: &[usize],
        adapter_name: Option<&str>,
    ) -> Result<PackedTappedSpans> {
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
                if b_sz > 1 {
                    for pos in 0..len {
                        flat_pos.push(pos as u32);
                    }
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
                if b_sz > 1 {
                    for pos in 0..len {
                        flat_pos.push(pos as u32);
                    }
                }
                total_tokens += len;
                cu_seqlens_vec.push(total_tokens as u32);
            }
            Tensor::cat(&emb_parts, 0)?
        };

        let total_tokens = *cu_seqlens_vec.last().unwrap_or(&0) as usize;
        let cu_seqlens = Tensor::from_vec(cu_seqlens_vec.clone(), b_sz + 1, &self.device)?;

        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        if b_sz == 1 {
            for (&key, cache) in &self.rope_caches {
                let cos_t = cache.cos.narrow(0, 0, total_tokens)?.contiguous()?;
                let sin_t = cache.sin.narrow(0, 0, total_tokens)?.contiguous()?;
                rope_tok.insert(key, (cos_t, sin_t));
            }
        } else {
            let pos_ids = Tensor::from_vec(flat_pos, total_tokens, &self.device)?;
            for (&key, cache) in &self.rope_caches {
                let cos_t = cache.cos.index_select(&pos_ids, 0)?.contiguous()?;
                let sin_t = cache.sin.index_select(&pos_ids, 0)?.contiguous()?;
                rope_tok.insert(key, (cos_t, sin_t));
            }
        }

        // Compute window token indices ONCE up front so each tapped layer immediately gathers
        // only [total_qo_tokens, D] instead of retaining full [total_tokens, D] activations.
        let mut qo_indices: Vec<u32> = Vec::new();
        let mut item_windows: Vec<(usize, usize, usize)> = Vec::with_capacity(b_sz);
        for (b, pass) in passes.iter().enumerate() {
            let seq_offset = cu_seqlens_vec[b] as usize;
            let (w_start, w_end) = pass.qo_window();
            let w_len = w_end.saturating_sub(w_start);
            let packed_off = qo_indices.len();
            let base = seq_offset + w_start;
            for t in 0..w_len {
                qo_indices.push((base + t) as u32);
            }
            item_windows.push((packed_off, w_start, w_len));
        }

        let total_qo_tokens = qo_indices.len();
        let qo_idx_t = if total_qo_tokens > 0 && b_sz > 1 {
            Some(Tensor::from_vec(qo_indices, total_qo_tokens, &self.device)?)
        } else {
            None
        };

        let gather_varlen_qo_raw = |t: &Tensor| -> candle_core::Result<Tensor> {
            if total_qo_tokens == 0 {
                Tensor::zeros((0, self.hidden_size), t.dtype(), &self.device)
            } else if b_sz == 1 {
                let (_, w_start, w_len) = item_windows[0];
                t.narrow(0, w_start, w_len)?.contiguous()
            } else {
                let idx_t = qo_idx_t
                    .as_ref()
                    .expect("qo_idx_t present when total_qo_tokens > 0 && b_sz > 1");
                t.index_select(idx_t, 0)
            }
        };

        let wanted: HashSet<usize> = selected_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(selected_indices.len());
        let last_idx = self.num_layers.saturating_sub(1);

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            hidden = layer.forward_varlen(&hidden, cos_t, sin_t, &cu_seqlens, max_seqlen, adapter_name)?;
            if i < last_idx && wanted.contains(&i) {
                captured.insert(i, gather_varlen_qo_raw(&hidden)?.to_dtype(DType::F32)?);
            }
        }
        drop(cu_seqlens);
        drop(rope_tok);

        if wanted.contains(&last_idx) {
            let tap = if total_qo_tokens == 0 {
                Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
            } else {
                let gathered_last = gather_varlen_qo_raw(&hidden)?;
                rms_norm(&gathered_last, &self.norm, self.rms_norm_eps)?.to_dtype(DType::F32)?
            };
            captured.insert(last_idx, tap);
        }
        drop(hidden);

        let mut layer_taps = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            layer_taps.push(captured[&idx].clone());
        }
        Ok(PackedTappedSpans {
            layer_taps,
            item_windows,
            total_qo_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_mask_gpu_matches_expected_window_entries() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let seq = 7;
        let win = 2;
        let m = build_band_mask_gpu(0, seq, 0, seq, win, &dev)?;
        let rows = m.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        for (i, row) in rows.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                let expected = if i.abs_diff(j) <= win { 0.0 } else { -1e9 };
                assert_eq!(val, expected, "mismatch at ({i}, {j})");
            }
        }
        Ok(())
    }

    #[test]
    fn blocked_sliding_window_matches_dense_attention_with_padding() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let (b_sz, heads, seq_len, head_dim) = (2, 2, 13, 4);
        let window = 4;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let valid_lens = [13usize, 9usize];

        let mk = |offset: f32| -> candle_core::Result<Tensor> {
            let n = b_sz * heads * seq_len * head_dim;
            let data: Vec<f32> = (0..n).map(|i| (((i as f32) + offset) * 0.17).sin()).collect();
            Tensor::from_vec(data, (b_sz, heads, seq_len, head_dim), &dev)
        };
        let q = mk(0.3)?;
        let k = mk(1.1)?;
        let v = mk(2.7)?;

        let band_full = build_band_mask_gpu(0, seq_len, 0, seq_len, window, &dev)?;
        let pad_mask = key_pad_to_additive_mask(&valid_lens, seq_len, &dev)?;
        let ref_out = dense_attention(&q, &k, &v, scale, Some(&band_full), pad_mask.as_ref())?;

        let canon_band = build_band_mask_gpu(window, window, 0, 3 * window, window, &dev)?;
        let blk_out = blocked_sliding_window_attention(
            &q,
            &k,
            &v,
            window,
            scale,
            &canon_band,
            pad_mask.as_ref(),
        )?;

        for (b, &vlen) in valid_lens.iter().enumerate() {
            let r = ref_out.i(b)?.narrow(1, 0, vlen)?.flatten_all()?.to_vec1::<f32>()?;
            let o = blk_out.i(b)?.narrow(1, 0, vlen)?.flatten_all()?.to_vec1::<f32>()?;
            for (idx, (&rv, &ov)) in r.iter().zip(o.iter()).enumerate() {
                assert!(
                    (rv - ov).abs() < 1e-5,
                    "batch {b} elem {idx}: ref={rv} blocked={ov}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dense_attention_f16_preserves_dtype_and_padding_invariance() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let (b_sz, heads, seq_len, head_dim) = (2, 2, 6, 4);
        let scale = 1.0 / (head_dim as f64).sqrt();
        let valid_lens = [6usize, 4usize];

        let mk = |offset: f32| -> candle_core::Result<Tensor> {
            let n = b_sz * heads * seq_len * head_dim;
            let data: Vec<f32> = (0..n).map(|i| (((i as f32) + offset) * 0.23).cos()).collect();
            Tensor::from_vec(data, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)
        };
        let q = mk(0.1)?;
        let k = mk(0.9)?;
        let v = mk(1.7)?;
        let pad_mask = key_pad_to_additive_mask(&valid_lens, seq_len, &dev)?;

        let out = dense_attention(&q, &k, &v, scale, None, pad_mask.as_ref())?;
        assert_eq!(out.dtype(), DType::F16);

        // Perturb padded key/value positions for batch item 1 (indices >= 4): valid rows must not change.
        let mut k_mod_vals = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut v_mod_vals = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for h in 0..heads {
            for pos in 4..seq_len {
                for d in 0..head_dim {
                    let idx = ((1 * heads + h) * seq_len + pos) * head_dim + d;
                    k_mod_vals[idx] += 5.0;
                    v_mod_vals[idx] -= 10.0;
                }
            }
        }
        let k2 = Tensor::from_vec(k_mod_vals, (b_sz, heads, seq_len, head_dim), &dev)?
            .to_dtype(DType::F16)?;
        let v2 = Tensor::from_vec(v_mod_vals, (b_sz, heads, seq_len, head_dim), &dev)?
            .to_dtype(DType::F16)?;
        let out2 = dense_attention(&q, &k2, &v2, scale, None, pad_mask.as_ref())?;

        let a = out.i(1)?.narrow(1, 0, 4)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let b = out2.i(1)?.narrow(1, 0, 4)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (idx, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
            assert!((av - bv).abs() < 1e-3, "pad leak at {idx}: {av} vs {bv}");
        }
        Ok(())
    }

    #[test]
    fn f16_attention_prescale_avoids_overflow_nan() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let (b_sz, heads, seq_len, head_dim) = (1, 1, 6, 128);
        let scale = 1.0 / (head_dim as f64).sqrt();
        // Unscaled dot product = 128 * 30 * 30 = 115_200 > FP16 max (65504); pre-scaled is ~10_182 (finite).
        let q = Tensor::full(30.0f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;
        let k = Tensor::full(30.0f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;
        let v = Tensor::full(1.5f32, (b_sz, heads, seq_len, head_dim), &dev)?.to_dtype(DType::F16)?;

        let dense_out = dense_attention(&q, &k, &v, scale, None, None)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (idx, &val) in dense_out.iter().enumerate() {
            assert!(val.is_finite() && (val - 1.5).abs() < 1e-2, "dense idx {idx}: {val}");
        }

        let window = 2;
        let canon_band = build_band_mask_gpu(window, window, 0, 3 * window, window, &dev)?;
        let blk_out = blocked_sliding_window_attention(&q, &k, &v, window, scale, &canon_band, None)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (idx, &val) in blk_out.iter().enumerate() {
            assert!(val.is_finite() && (val - 1.5).abs() < 1e-2, "blocked idx {idx}: {val}");
        }
        Ok(())
    }
}
