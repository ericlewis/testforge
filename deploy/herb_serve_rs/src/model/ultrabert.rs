use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{embedding, linear_no_bias, ops, rotary_emb, Embedding, Module, VarBuilder};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, RwLock};

use crate::config::{AccelConfig, UltrabertConfig};
use crate::model::lora::{ModalityLoRAConfig, ModalityLoRAWeights};
use crate::model::nn_ops::key_pad_to_additive_mask;
use crate::model::quant::cuda_graph::{
    disable_single_stream_event_tracking, is_capture_safe_device, CudaGraphBucketCache,
    GraphBucketKey,
};
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
use crate::model::quant::cuda_graph::{select_strict_seq_bucket, DEFAULT_SEQ_BUCKETS};
#[cfg(feature = "cuda")]
use crate::model::quant::fp8_gemm::{
    cast_bf16_to_fp8_with_scale_buf_into, copy_bf16_into_view, qkv_scale_split_bf16,
    quantize_bf16_to_fp8_dynamic_masked_into, residual_scale_add_bf16, rmsnorm_amax_bf16_into,
    swiglu_scale_amax_bf16, CuBlasLtFp8Context, Fp8DynamicScaleBuf, NativeFp8Linear,
};
use crate::model::span_head::{LoraPair, SpanAdapterWeights, TaskLoRALinear};
use crate::render::SequencePass;
use std::sync::Arc;

/// Packed `[total_qo_tokens, hidden_size]` FP32 taps across all items in a micro-batch.
/// Allows `LayerScalarMix` and `AttentiveSpanPool` to run in O(n_taps) batched CUDA kernels
/// instead of O(batch_size * (n_taps + num_options)) serial launches.
pub struct PackedTappedSpans {
    pub layer_taps: Vec<Tensor>,
    /// Optional zero-copy `[n_taps, seq_bucket, hidden_size]` BF16 tensor produced by the
    /// B=1 CUDA Graph fast path so `LayerScalarMix` can fuse window slicing, per-tap RMSNorm,
    /// weighted sum, and BF16->F32 cast into a single CUDA kernel.
    pub stacked_bf16_taps: Option<Tensor>,
    /// Per-item `(packed_token_offset, qo_window_start, qo_window_len)`.
    pub item_windows: Vec<(usize, usize, usize)>,
    pub total_qo_tokens: usize,
}

const DENSE_WINDOW_SEQ_LIMIT: usize = 512;

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dtype() == DType::BF16 && x.rank() == 2 {
        if let Ok((rows, hidden)) = x.dims2() {
            if hidden % 8 == 0 && x.is_contiguous() {
                if let Ok(out) = Tensor::zeros((rows, hidden), DType::BF16, x.device()) {
                    if rmsnorm_amax_bf16_into(x, weight, &out, None, eps, None).is_ok() {
                        return Ok(out);
                    }
                }
            }
        }
    }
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

#[cfg(feature = "cuda")]
struct LayerFp8Weights {
    qkv_proj: NativeFp8Linear,
    /// `None` on wide-head backbones (`head_dim >= 128`, e.g. wide-head `UltraBERT`) where keeping
    /// unnormalized FA2 `o_proj` (~8% of layer weights) in BF16 cuts probability drift 2x.
    o_proj: Option<NativeFp8Linear>,
    gate_up_proj: NativeFp8Linear,
    down_proj: NativeFp8Linear,
}

#[cfg(feature = "cuda")]
struct Fp8LayerScratch {
    buf_norm: Tensor,
    buf_h_fp8: Tensor,
    buf_i_fp8: Tensor,
    scale_buf: Fp8DynamicScaleBuf,
    buf_qkv: Tensor,
    buf_q: Tensor,
    buf_k: Tensor,
    buf_v: Tensor,
    buf_o: Tensor,
    buf_gate_up: Tensor,
    buf_act: Tensor,
    buf_dn: Tensor,
    buf_h_mid: Tensor,
    buf_h_ping: Tensor,
    buf_h_pong: Tensor,
}

// SAFETY: Access to Fp8LayerScratch is serialized on the single GPU worker stream.
#[cfg(feature = "cuda")]
unsafe impl Send for Fp8LayerScratch {}
#[cfg(feature = "cuda")]
unsafe impl Sync for Fp8LayerScratch {}

#[cfg(feature = "cuda")]
impl Fp8LayerScratch {
    fn new(
        total_tokens: usize,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        inter_size: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            buf_norm: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
            buf_h_fp8: Tensor::zeros((total_tokens, hidden_size), DType::U8, device)?,
            buf_i_fp8: Tensor::zeros((total_tokens, inter_size), DType::U8, device)?,
            scale_buf: Fp8DynamicScaleBuf::new(device)?,
            buf_qkv: Tensor::zeros((total_tokens, q_dim + 2 * kv_dim), DType::BF16, device)?,
            buf_q: Tensor::zeros((total_tokens, q_dim), DType::BF16, device)?,
            buf_k: Tensor::zeros((total_tokens, kv_dim), DType::BF16, device)?,
            buf_v: Tensor::zeros((total_tokens, kv_dim), DType::BF16, device)?,
            buf_o: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
            buf_gate_up: Tensor::zeros((total_tokens, 2 * inter_size), DType::BF16, device)?,
            buf_act: Tensor::zeros((total_tokens, inter_size), DType::BF16, device)?,
            buf_dn: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
            buf_h_mid: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
            buf_h_ping: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
            buf_h_pong: Tensor::zeros((total_tokens, hidden_size), DType::BF16, device)?,
        })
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
    #[cfg(feature = "cuda")]
    fp8_weights: Option<LayerFp8Weights>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    #[allow(dead_code)]
    intermediate_size: usize,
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
            #[cfg(feature = "cuda")]
            fp8_weights: None,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: cfg.intermediate_size,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            local_window: cfg.window_for_layer(layer_idx),
            rope_key: rope_theta.to_bits(),
        })
    }

    #[cfg(feature = "cuda")]
    fn init_fp8_weights(&mut self) -> Result<()> {
        let qkv_w = Tensor::cat(
            &[
                self.q_proj.base.weight(),
                self.k_proj.base.weight(),
                self.v_proj.base.weight(),
            ],
            0,
        )?;
        let gate_up_w = Tensor::cat(
            &[self.gate_proj.base.weight(), self.up_proj.base.weight()],
            0,
        )?;
        let o_proj = if self.intermediate_size >= 2048 {
            None
        } else {
            Some(NativeFp8Linear::from_float_tensor(self.o_proj.base.weight(), true)?)
        };
        self.fp8_weights = Some(LayerFp8Weights {
            qkv_proj: NativeFp8Linear::from_float_tensor(&qkv_w, true)?,
            o_proj,
            gate_up_proj: NativeFp8Linear::from_float_tensor(&gate_up_w, true)?,
            down_proj: NativeFp8Linear::from_float_tensor(self.down_proj.base.weight(), true)?,
        });
        Ok(())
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
    fn forward_varlen_prefix_kv(
        &self,
        hidden_states: &Tensor, // [S, hidden_size]
        cos_tok: &Tensor,       // [S, head_dim / 2]
        sin_tok: &Tensor,       // [S, head_dim / 2]
        cu_seqlens: &Tensor,    // [2] U32 ([0, S])
        prefix_len: usize,
        adapter_name: Option<&str>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;
        let q = self
            .q_proj
            .forward(&normed, adapter_name)?
            .reshape((1, prefix_len, self.num_heads, self.head_dim))?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&normed, adapter_name)?
            .reshape((1, prefix_len, self.num_kv_heads, self.head_dim))?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&normed, adapter_name)?
            .reshape((prefix_len, self.num_kv_heads, self.head_dim))?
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
            prefix_len,
            prefix_len,
            scale,
            self.local_window,
            self.local_window,
        )?;
        let attn_out = attn_out.reshape((prefix_len, self.num_heads * self.head_dim))?;
        let attn_out = self.o_proj.forward(&attn_out, adapter_name)?;
        let hidden_states = (residual + attn_out)?;
        let residual = &hidden_states;
        let normed = rms_norm(&hidden_states, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let mlp_out = self.mlp(&normed, adapter_name)?;
        Ok(((residual + mlp_out)?, (k, v)))
    }

    #[cfg(feature = "flash-attn")]
    #[allow(clippy::too_many_arguments)]
    fn forward_varlen_with_prefix_kv(
        &self,
        hidden_states: &Tensor, // [total_q, hidden_size]
        cos_tok: &Tensor,       // [total_q, head_dim / 2]
        sin_tok: &Tensor,       // [total_q, head_dim / 2]
        k_prefix: &Tensor,      // [S, num_kv_heads, head_dim]
        v_prefix: &Tensor,      // [S, num_kv_heads, head_dim]
        q_ranges: &[(usize, usize)],
        cu_seqlens_q: &Tensor,
        cu_seqlens_k: &Tensor,
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        adapter_name: Option<&str>,
    ) -> Result<Tensor> {
        let (total_q, _) = hidden_states.dims2()?;
        let residual = hidden_states;
        let normed = rms_norm(hidden_states, &self.input_layernorm, self.rms_norm_eps)?;
        let q = self
            .q_proj
            .forward(&normed, adapter_name)?
            .reshape((1, total_q, self.num_heads, self.head_dim))?
            .contiguous()?;
        let k_q = self
            .k_proj
            .forward(&normed, adapter_name)?
            .reshape((1, total_q, self.num_kv_heads, self.head_dim))?
            .contiguous()?;
        let v_q = self
            .v_proj
            .forward(&normed, adapter_name)?
            .reshape((total_q, self.num_kv_heads, self.head_dim))?
            .contiguous()?;
        let q = rotary_emb::rope_thd(&q, cos_tok, sin_tok)?.squeeze(0)?;
        let k_q = rotary_emb::rope_thd(&k_q, cos_tok, sin_tok)?.squeeze(0)?;

        let mut k_parts: Vec<Tensor> = Vec::with_capacity(q_ranges.len() * 2);
        let mut v_parts: Vec<Tensor> = Vec::with_capacity(q_ranges.len() * 2);
        for &(qs, ql) in q_ranges {
            k_parts.push(k_prefix.clone());
            v_parts.push(v_prefix.clone());
            if ql > 0 {
                k_parts.push(k_q.narrow(0, qs, ql)?);
                v_parts.push(v_q.narrow(0, qs, ql)?);
            }
        }
        let k_all = Tensor::cat(&k_parts, 0)?;
        let v_all = Tensor::cat(&v_parts, 0)?;

        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let attn_out = candle_flash_attn::flash_attn_varlen_windowed(
            &q,
            &k_all,
            &v_all,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            scale,
            self.local_window,
            self.local_window,
        )?;
        let attn_out = attn_out.reshape((total_q, self.num_heads * self.head_dim))?;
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

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    #[allow(clippy::too_many_arguments)]
    fn forward_varlen_fp8(
        &self,
        layer_idx: usize,
        hidden_states: &Tensor,
        cos_tok: &Tensor,
        sin_tok: &Tensor,
        cu_seqlens: &Tensor,
        amax_cu: Option<&Tensor>,
        max_seqlen: usize,
        fp8_ctx: &CuBlasLtFp8Context,
        scratch: &Fp8LayerScratch,
        direct_out: Option<&Tensor>,
    ) -> Result<Tensor> {
        let fp8 = self
            .fp8_weights
            .as_ref()
            .context("forward_varlen_fp8 called without initialized fp8_weights")?;
        let (total_tokens, hidden) = hidden_states.dims2()?;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        // Fused vectorized RMSNorm + valid-row amax (1.8 us vs 11.8 + 1.7 us) -> vec4 FP8 cast.
        rmsnorm_amax_bf16_into(
            hidden_states,
            &self.input_layernorm,
            &scratch.buf_norm,
            amax_cu,
            self.rms_norm_eps,
            Some(&scratch.scale_buf),
        )?;
        cast_bf16_to_fp8_with_scale_buf_into(&scratch.buf_norm, &scratch.buf_h_fp8, &scratch.scale_buf)?;
        fp8.qkv_proj.matmul_fp8_into(
            fp8_ctx,
            &scratch.buf_h_fp8,
            Some(&scratch.scale_buf.scale_pair),
            &scratch.buf_qkv,
        )?;
        let qkv_rel = fp8
            .qkv_proj
            .channel_rel_scale()
            .context("qkv_proj missing per-channel rel_scale")?;
        qkv_scale_split_bf16(
            &scratch.buf_qkv,
            qkv_rel,
            &scratch.buf_q,
            &scratch.buf_k,
            &scratch.buf_v,
            total_tokens,
            q_dim,
            kv_dim,
        )?;

        let q = scratch
            .buf_q
            .reshape((1, total_tokens, self.num_heads, self.head_dim))?;
        let k = scratch
            .buf_k
            .reshape((1, total_tokens, self.num_kv_heads, self.head_dim))?;
        let v = scratch
            .buf_v
            .reshape((total_tokens, self.num_kv_heads, self.head_dim))?;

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
        let attn_out = attn_out.reshape((total_tokens, q_dim))?;

        let h_mid = if let Some(ref fp8_o) = fp8.o_proj {
            quantize_bf16_to_fp8_dynamic_masked_into(
                &attn_out,
                &scratch.buf_h_fp8,
                &scratch.scale_buf,
                amax_cu,
            )?;
            fp8_o.matmul_fp8_into(
                fp8_ctx,
                &scratch.buf_h_fp8,
                Some(&scratch.scale_buf.scale_pair),
                &scratch.buf_o,
            )?;
            let o_rel = fp8_o
                .channel_rel_scale()
                .context("o_proj missing per-channel rel_scale")?;
            residual_scale_add_bf16(
                hidden_states,
                &scratch.buf_o,
                o_rel,
                &scratch.buf_h_mid,
                total_tokens,
                hidden,
            )?;
            scratch.buf_h_mid.clone()
        } else {
            let o_out = self.o_proj.base.forward(&attn_out)?;
            (hidden_states + o_out)?
        };

        // Fused vectorized post-attn RMSNorm + valid-row amax -> vec4 FP8 cast.
        rmsnorm_amax_bf16_into(
            &h_mid,
            &self.post_attention_layernorm,
            &scratch.buf_norm,
            amax_cu,
            self.rms_norm_eps,
            Some(&scratch.scale_buf),
        )?;
        cast_bf16_to_fp8_with_scale_buf_into(&scratch.buf_norm, &scratch.buf_h_fp8, &scratch.scale_buf)?;
        fp8.gate_up_proj.matmul_fp8_into(
            fp8_ctx,
            &scratch.buf_h_fp8,
            Some(&scratch.scale_buf.scale_pair),
            &scratch.buf_gate_up,
        )?;
        let gu_rel = fp8
            .gate_up_proj
            .channel_rel_scale()
            .context("gate_up_proj missing per-channel rel_scale")?;
        // Fused per-channel scale + SwiGLU + valid-row amax -> vec4 FP8 cast.
        swiglu_scale_amax_bf16(
            &scratch.buf_gate_up,
            gu_rel,
            &scratch.buf_act,
            amax_cu,
            total_tokens,
            self.intermediate_size,
            &scratch.scale_buf,
        )?;
        cast_bf16_to_fp8_with_scale_buf_into(
            &scratch.buf_act,
            &scratch.buf_i_fp8,
            &scratch.scale_buf,
        )?;
        fp8.down_proj.matmul_fp8_into(
            fp8_ctx,
            &scratch.buf_i_fp8,
            Some(&scratch.scale_buf.scale_pair),
            &scratch.buf_dn,
        )?;
        let dn_rel = fp8
            .down_proj
            .channel_rel_scale()
            .context("down_proj missing per-channel rel_scale")?;
        let out_buf = if let Some(target) = direct_out {
            target
        } else if (layer_idx & 1) == 0 {
            &scratch.buf_h_ping
        } else {
            &scratch.buf_h_pong
        };
        residual_scale_add_bf16(
            &h_mid,
            &scratch.buf_dn,
            dn_rel,
            out_buf,
            total_tokens,
            hidden,
        )?;
        Ok(out_buf.clone())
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
    #[allow(dead_code)]
    rope_bucket_cache: RwLock<HashMap<usize, Arc<HashMap<u64, (Tensor, Tensor)>>>>,
    dense_band_masks: RwLock<HashMap<usize, Tensor>>,
    blocked_band_masks: RwLock<HashMap<usize, Tensor>>,
    #[cfg(feature = "cuda")]
    fp8_ctx: Option<Arc<CuBlasLtFp8Context>>,
    #[cfg(feature = "cuda")]
    fp8_scratch_cache: Mutex<HashMap<usize, Arc<Fp8LayerScratch>>>,
    #[cfg(feature = "cuda")]
    taps_arena_cache: Mutex<HashMap<(usize, usize), Tensor>>,
    #[allow(dead_code)]
    graph_cache: Mutex<CudaGraphBucketCache<GraphBucketKey>>,
    #[allow(dead_code)]
    cuda_graph_enabled: bool,
    #[allow(dead_code)]
    native_fp8_enabled: bool,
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
        let accel = AccelConfig::from_env();
        if accel.cuda_graph && device.is_cuda() {
            // SAFETY: herb-serve executes all CUDA work on a single dedicated stream/worker.
            unsafe {
                let _ = disable_single_stream_event_tracking(device);
            }
        }

        let root_vb = if vb.contains_tensor("embed_tokens.weight") {
            vb
        } else if vb.contains_tensor("ultrabase.embed_tokens.weight") {
            vb.pp("ultrabase")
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

        #[cfg(feature = "cuda")]
        let (fp8_ctx, native_fp8_enabled) = if accel.native_fp8
            && device.is_cuda()
            && dtype == DType::BF16
        {
            let ctx = CuBlasLtFp8Context::new(device)?;
            let n_layers = layers.len();
            // Pre-Blackwell FP8 Tensor Cores (Ada sm_89 / Hopper sm_90) accumulate partial sums
            // in reduced 14-bit mantissa precision before periodic FP32 promotion, so keep 2
            // boundary layers at each end (0,1 and N-2,N-1) in BF16 on sm_89/sm_90 vs 1 at each
            // end on Blackwell (sm_100+/sm_121 full FP32 FP8 MMA accumulators).
            let boundary = if ctx.compute_cap_major() < 10 {
                2usize
            } else {
                1usize
            };
            let mut quantized_layers = 0usize;
            for (idx, layer) in layers.iter_mut().enumerate() {
                if n_layers <= 2 * boundary || (idx >= boundary && idx + boundary < n_layers) {
                    layer.init_fp8_weights()?;
                    quantized_layers += 1;
                }
            }
            tracing::info!(
                quantized_layers,
                total_layers = n_layers,
                cc_major = ctx.compute_cap_major(),
                boundary_bf16 = boundary,
                "Initialized native cuBLASLt FP8 E4M3FN Tensor Core weights on UltraBERT backbone"
            );
            (Some(ctx), true)
        } else {
            (None, false)
        };
        #[cfg(not(feature = "cuda"))]
        let native_fp8_enabled = false;

        let cuda_graph_enabled =
            accel.cuda_graph && device.is_cuda() && dtype == DType::BF16 && is_capture_safe_device(device);
        if cuda_graph_enabled {
            tracing::info!("Enabled CUDA Graph bucket capture on UltraBERT backbone");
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
            rope_bucket_cache: RwLock::new(HashMap::new()),
            dense_band_masks: RwLock::new(HashMap::new()),
            blocked_band_masks: RwLock::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            fp8_ctx,
            #[cfg(feature = "cuda")]
            fp8_scratch_cache: Mutex::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            taps_arena_cache: Mutex::new(HashMap::new()),
            graph_cache: Mutex::new(CudaGraphBucketCache::new(32)),
            cuda_graph_enabled,
            native_fp8_enabled,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            hidden_size: cfg.hidden_size,
            num_layers: cfg.num_hidden_layers,
            max_pos,
            dtype,
            device: device.clone(),
        })
    }

    #[cfg(feature = "flash-attn")]
    fn cached_rope_for_bucket(&self, seq_bucket: usize) -> Result<Arc<HashMap<u64, (Tensor, Tensor)>>> {
        if let Ok(cache) = self.rope_bucket_cache.read() {
            if let Some(hit) = cache.get(&seq_bucket) {
                return Ok(hit.clone());
            }
        }
        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            let cos_t = cache.cos.narrow(0, 0, seq_bucket)?.contiguous()?;
            let sin_t = cache.sin.narrow(0, 0, seq_bucket)?.contiguous()?;
            rope_tok.insert(key, (cos_t, sin_t));
        }
        let arc = Arc::new(rope_tok);
        if let Ok(mut cache) = self.rope_bucket_cache.write() {
            cache.insert(seq_bucket, arc.clone());
        }
        Ok(arc)
    }

    #[cfg(all(feature = "cuda", feature = "flash-attn"))]
    fn fp8_scratch_for_tokens(
        &self,
        total_tokens: usize,
        persist: bool,
    ) -> Result<Option<(Arc<CuBlasLtFp8Context>, Arc<Fp8LayerScratch>)>> {
        let Some(ref ctx) = self.fp8_ctx else {
            return Ok(None);
        };
        let Some(l0) = self.layers.first() else {
            return Ok(None);
        };
        if persist {
            let mut guard = self
                .fp8_scratch_cache
                .lock()
                .map_err(|e| anyhow::anyhow!("fp8_scratch_cache lock poisoned: {e}"))?;
            if let Some(hit) = guard.get(&total_tokens) {
                return Ok(Some((ctx.clone(), hit.clone())));
            }
            let scratch = Arc::new(Fp8LayerScratch::new(
                total_tokens,
                self.hidden_size,
                l0.num_heads * l0.head_dim,
                l0.num_kv_heads * l0.head_dim,
                l0.intermediate_size,
                &self.device,
            )?);
            guard.insert(total_tokens, scratch.clone());
            Ok(Some((ctx.clone(), scratch)))
        } else {
            let scratch = Arc::new(Fp8LayerScratch::new(
                total_tokens,
                self.hidden_size,
                l0.num_heads * l0.head_dim,
                l0.num_kv_heads * l0.head_dim,
                l0.intermediate_size,
                &self.device,
            )?);
            Ok(Some((ctx.clone(), scratch)))
        }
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

    /// Attach flat `ModalityLoRA` (`lora_A` / `lora_B`) weights from a single-checkpoint
    /// `herb_150m_ge2_graft` bundle under adapter `"modality"` while leaving base `Linear`
    /// projections untouched (`has_media=false` executes `base.forward` with `0` LoRA compute).
    pub fn attach_modality_lora(
        &mut self,
        lora_cfg: &ModalityLoRAConfig,
        vb: &VarBuilder,
    ) -> Result<usize> {
        let root_vb = if vb.contains_tensor("embed_tokens.weight") {
            vb.clone()
        } else if vb.contains_tensor("ultrabase.embed_tokens.weight") {
            vb.pp("ultrabase")
        } else if vb.contains_tensor("backbone.embed_tokens.weight") {
            vb.pp("backbone")
        } else if vb.contains_tensor("ultrabert.embed_tokens.weight") {
            vb.pp("ultrabert")
        } else {
            vb.clone()
        };

        let mut attached = 0usize;
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if !lora_cfg.applies_to_layer(layer_idx) {
                continue;
            }
            let layer_vb = root_vb.pp("layers").pp(layer_idx);
            let targets: [(&str, &str, &mut TaskLoRALinear); 7] = [
                ("self_attn", "q_proj", &mut layer.q_proj),
                ("self_attn", "k_proj", &mut layer.k_proj),
                ("self_attn", "v_proj", &mut layer.v_proj),
                ("self_attn", "o_proj", &mut layer.o_proj),
                ("mlp", "gate_proj", &mut layer.gate_proj),
                ("mlp", "up_proj", &mut layer.up_proj),
                ("mlp", "down_proj", &mut layer.down_proj),
            ];
            for (parent, proj_name, target) in targets {
                if !lora_cfg.targets_proj(proj_name) {
                    continue;
                }
                let (out_f, in_f) = target.base.weight().dims2()?;
                let proj_vb = layer_vb.pp(parent).pp(proj_name);
                if let Some(w) = ModalityLoRAWeights::try_load(
                    in_f,
                    out_f,
                    lora_cfg.rank,
                    lora_cfg.alpha,
                    &proj_vb,
                )? {
                    let pair = LoraPair::new(w.lora_a, w.lora_b, w.alpha)?;
                    target.insert_adapter("modality", pair);
                    attached += 1;
                }
            }
        }
        Ok(attached)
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
                stacked_bf16_taps: None,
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
            return self.forward_varlen_tapped_spans_packed(passes, selected_indices, pad_id, adapter);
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
            let mut taps = Vec::with_capacity(selected_indices.len());
            if !packed.layer_taps.is_empty() {
                for layer_t in &packed.layer_taps {
                    let sliced = if w_len > 0 {
                        layer_t.narrow(0, offset, w_len)?
                    } else {
                        Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
                    };
                    taps.push(sliced);
                }
            } else if let Some(ref stacked) = packed.stacked_bf16_taps {
                for tap_i in 0..selected_indices.len() {
                    let sliced = if w_len > 0 {
                        stacked
                            .i(tap_i)?
                            .narrow(0, w_start, w_len)?
                            .contiguous()?
                            .to_dtype(DType::F32)?
                    } else {
                        Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?
                    };
                    taps.push(sliced);
                }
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

    /// Runs the full-bidirectional backbone on pre-built `inputs_embeds` (`[L_i, H]` per item)
    /// with an optional gated task LoRA adapter (`adapter_name`).
    pub fn forward_last_hidden_embeds_with_adapter(
        &self,
        embeds_batch: &[&Tensor],
        adapter_name: Option<&str>,
    ) -> Result<Vec<Tensor>> {
        let empty_ids: Vec<&[u32]> = vec![&[]; embeds_batch.len()];
        let pref_opts: Vec<Option<&Tensor>> = embeds_batch.iter().copied().map(Some).collect();
        self.forward_last_hidden_with_adapter(&empty_ids, Some(&pref_opts), 0, adapter_name)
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
            stacked_bf16_taps: None,
            item_windows,
            total_qo_tokens,
        })
    }

    #[cfg(feature = "flash-attn")]
    fn forward_varlen_tapped_spans_packed(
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

        // Fast path: CUDA Graph bucket capture (B=1, text-only, unpadded_len < max bucket).
        // Pads input_ids -> seq_bucket and passes cu_seqlens = [0, unpadded_len, seq_bucket]
        // directly HtoD into captured Vars, writing tapped layers zero-copy into a persistent
        // `[n_taps, seq_bucket, hidden]` BF16 arena in a single cuGraphLaunch!
        #[cfg(feature = "cuda")]
        if self.cuda_graph_enabled
            && b_sz == 1
            && !has_media
            && self.dtype == DType::BF16
            && is_capture_safe_device(&self.device)
        {
            let pass = &passes[0];
            let unpadded_len = pass.unpadded_len;
            if unpadded_len > 0 && !selected_indices.is_empty() {
                if let Some(seq_bucket) = select_strict_seq_bucket(unpadded_len, DEFAULT_SEQ_BUCKETS)
                {
                    if seq_bucket <= self.max_pos {
                        let (w_start, w_end) = pass.qo_window();
                        let w_len = w_end.saturating_sub(w_start);
                        let mut padded_ids = Vec::with_capacity(seq_bucket);
                        padded_ids.extend_from_slice(&pass.input_ids[..unpadded_len]);
                        padded_ids.resize(seq_bucket, pad_id);
                        let cu_arr = [0u32, unpadded_len as u32, seq_bucket as u32];

                        let rope_tok = self.cached_rope_for_bucket(seq_bucket)?;
                        let fp8_bundle = if self.native_fp8_enabled && adapter_name.is_none() {
                            self.fp8_scratch_for_tokens(seq_bucket, true)?
                        } else {
                            None
                        };

                        let n_taps = selected_indices.len();
                        let taps_arena = {
                            let mut guard = self
                                .taps_arena_cache
                                .lock()
                                .map_err(|e| anyhow::anyhow!("taps_arena_cache poisoned: {e}"))?;
                            if let Some(hit) = guard.get(&(n_taps, seq_bucket)) {
                                hit.clone()
                            } else {
                                let t = Tensor::zeros(
                                    (n_taps, seq_bucket, self.hidden_size),
                                    DType::BF16,
                                    &self.device,
                                )?;
                                guard.insert((n_taps, seq_bucket), t.clone());
                                t
                            }
                        };

                        let mut layer_to_tap_slot: HashMap<usize, usize> =
                            HashMap::with_capacity(n_taps);
                        for (slot, &idx) in selected_indices.iter().enumerate() {
                            layer_to_tap_slot.insert(idx, slot);
                        }
                        let last_idx = self.num_layers.saturating_sub(1);
                        let key = GraphBucketKey::new(adapter_name, 1, seq_bucket);

                        {
                            let mut cache = self
                                .graph_cache
                                .lock()
                                .map_err(|e| anyhow::anyhow!("graph_cache lock poisoned: {e}"))?;
                            cache.run_or_capture_u32_slices_static_out(
                                key,
                                &self.device,
                                &padded_ids,
                                &cu_arr,
                                &taps_arena,
                                |ids_v, cu_v| {
                                    let mut h = self.embed_tokens.forward(ids_v)?;
                                    for (i, layer) in self.layers.iter().enumerate() {
                                        let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
                                        let tap_slot_view = if i < last_idx {
                                            match layer_to_tap_slot.get(&i) {
                                                Some(&slot) => Some(taps_arena.i(slot)?),
                                                None => None,
                                            }
                                        } else {
                                            None
                                        };
                                        if let (Some((ref fp8_ctx, ref scratch)), true) =
                                            (&fp8_bundle, layer.fp8_weights.is_some())
                                        {
                                            h = layer.forward_varlen_fp8(
                                                i,
                                                &h,
                                                cos_t,
                                                sin_t,
                                                cu_v,
                                                Some(cu_v),
                                                seq_bucket,
                                                fp8_ctx,
                                                scratch,
                                                tap_slot_view.as_ref(),
                                            )?;
                                        } else {
                                            h = layer.forward_varlen(
                                                &h,
                                                cos_t,
                                                sin_t,
                                                cu_v,
                                                seq_bucket,
                                                adapter_name,
                                            )?;
                                            if let Some(ref slot_v) = tap_slot_view {
                                                copy_bf16_into_view(&h, slot_v)?;
                                            }
                                        }
                                    }
                                    if let Some(&last_slot) = layer_to_tap_slot.get(&last_idx) {
                                        let slot_v = taps_arena.i(last_slot)?;
                                        rmsnorm_amax_bf16_into(
                                            &h,
                                            &self.norm,
                                            &slot_v,
                                            None,
                                            self.rms_norm_eps,
                                            None,
                                        )?;
                                    }
                                    Ok(())
                                },
                            )?;
                        }

                        return Ok(PackedTappedSpans {
                            layer_taps: Vec::new(),
                            stacked_bf16_taps: Some(taps_arena),
                            item_windows: vec![(0, w_start, w_len)],
                            total_qo_tokens: w_len,
                        });
                    }
                }
            }
        }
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

        #[cfg(feature = "cuda")]
        let eager_fp8_bundle = if self.native_fp8_enabled
            && adapter_name.is_none()
            && self.dtype == DType::BF16
            && total_tokens > 0
        {
            self.fp8_scratch_for_tokens(total_tokens, false)?
        } else {
            None
        };

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            #[cfg(feature = "cuda")]
            if let (Some((ref fp8_ctx, ref scratch)), true) =
                (&eager_fp8_bundle, layer.fp8_weights.is_some())
            {
                hidden = layer.forward_varlen_fp8(
                    i,
                    &hidden,
                    cos_t,
                    sin_t,
                    &cu_seqlens,
                    None,
                    max_seqlen,
                    fp8_ctx,
                    scratch,
                    None,
                )?;
            } else {
                hidden = layer.forward_varlen(
                    &hidden,
                    cos_t,
                    sin_t,
                    &cu_seqlens,
                    max_seqlen,
                    adapter_name,
                )?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                hidden = layer.forward_varlen(
                    &hidden,
                    cos_t,
                    sin_t,
                    &cu_seqlens,
                    max_seqlen,
                    adapter_name,
                )?;
            }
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
            stacked_bf16_taps: None,
            item_windows,
            total_qo_tokens,
        })
    }

    #[cfg(feature = "flash-attn")]
    pub fn encode_state_prefix_kv(
        &self,
        prefix_ids: &[u32],
        adapter_name: Option<&str>,
    ) -> Result<StatePrefixKv> {
        let prefix_len = prefix_ids.len();
        if prefix_len == 0 || prefix_len > self.max_pos {
            anyhow::bail!("Invalid prefix_len={prefix_len} (max_pos={})", self.max_pos);
        }
        let ids_t = Tensor::from_vec(prefix_ids.to_vec(), prefix_len, &self.device)?;
        let mut hidden = self.embed_tokens.forward(&ids_t)?;
        let cu_seqlens = Tensor::from_vec(vec![0u32, prefix_len as u32], 2, &self.device)?;
        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            rope_tok.insert(
                key,
                (
                    cache.cos.narrow(0, 0, prefix_len)?.contiguous()?,
                    cache.sin.narrow(0, 0, prefix_len)?.contiguous()?,
                ),
            );
        }
        let mut layer_kv = Vec::with_capacity(self.num_layers);
        for layer in &self.layers {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            let (next_h, kv) = layer.forward_varlen_prefix_kv(
                &hidden,
                cos_t,
                sin_t,
                &cu_seqlens,
                prefix_len,
                adapter_name,
            )?;
            hidden = next_h;
            layer_kv.push(kv);
        }
        Ok(StatePrefixKv {
            prefix_len,
            layer_kv,
        })
    }

    #[cfg(feature = "flash-attn")]
    pub fn forward_tapped_spans_with_prefix_kv(
        &self,
        prefix_kv: &StatePrefixKv,
        suffix_passes: &[SequencePass],
        selected_indices: &[usize],
        adapter_name: Option<&str>,
    ) -> Result<PackedTappedSpans> {
        let b_sz = suffix_passes.len();
        if b_sz == 0 {
            return Ok(PackedTappedSpans {
                layer_taps: Vec::new(),
                stacked_bf16_taps: None,
                item_windows: Vec::new(),
                total_qo_tokens: 0,
            });
        }
        let s_len = prefix_kv.prefix_len;
        let mut flat_ids: Vec<u32> = Vec::new();
        let mut flat_pos: Vec<u32> = Vec::new();
        let mut q_ranges: Vec<(usize, usize)> = Vec::with_capacity(b_sz);
        let mut cu_q_vec: Vec<u32> = Vec::with_capacity(b_sz + 1);
        let mut cu_k_vec: Vec<u32> = Vec::with_capacity(b_sz + 1);
        cu_q_vec.push(0);
        cu_k_vec.push(0);
        let mut max_seqlen_q = 0usize;
        let mut total_k = 0usize;
        let mut item_windows: Vec<(usize, usize, usize)> = Vec::with_capacity(b_sz);

        for pass in suffix_passes {
            let ql = pass.unpadded_len;
            if s_len + ql > self.max_pos {
                anyhow::bail!("s_len + ql ({}) exceeds max_pos={}", s_len + ql, self.max_pos);
            }
            let qs = flat_ids.len();
            flat_ids.extend_from_slice(&pass.input_ids[..ql]);
            for pos in s_len..(s_len + ql) {
                flat_pos.push(pos as u32);
            }
            q_ranges.push((qs, ql));
            item_windows.push((qs, 0, ql));
            max_seqlen_q = max_seqlen_q.max(ql);
            cu_q_vec.push(flat_ids.len() as u32);
            total_k += s_len + ql;
            cu_k_vec.push(total_k as u32);
        }

        let total_q = flat_ids.len();
        let max_seqlen_k = s_len + max_seqlen_q;
        let ids_t = Tensor::from_vec(flat_ids, total_q, &self.device)?;
        let mut hidden = self.embed_tokens.forward(&ids_t)?;
        let cu_q = Tensor::from_vec(cu_q_vec, b_sz + 1, &self.device)?;
        let cu_k = Tensor::from_vec(cu_k_vec, b_sz + 1, &self.device)?;
        let pos_ids = Tensor::from_vec(flat_pos, total_q, &self.device)?;
        let mut rope_tok: HashMap<u64, (Tensor, Tensor)> = HashMap::new();
        for (&key, cache) in &self.rope_caches {
            rope_tok.insert(
                key,
                (
                    cache.cos.index_select(&pos_ids, 0)?.contiguous()?,
                    cache.sin.index_select(&pos_ids, 0)?.contiguous()?,
                ),
            );
        }

        let wanted: HashSet<usize> = selected_indices.iter().copied().collect();
        let mut captured: HashMap<usize, Tensor> = HashMap::with_capacity(selected_indices.len());
        let last_idx = self.num_layers.saturating_sub(1);
        for (i, layer) in self.layers.iter().enumerate() {
            let (cos_t, sin_t) = &rope_tok[&layer.rope_key];
            let (ref kp, ref vp) = prefix_kv.layer_kv[i];
            hidden = layer.forward_varlen_with_prefix_kv(
                &hidden,
                cos_t,
                sin_t,
                kp,
                vp,
                &q_ranges,
                &cu_q,
                &cu_k,
                max_seqlen_q,
                max_seqlen_k,
                adapter_name,
            )?;
            if i < last_idx && wanted.contains(&i) {
                captured.insert(i, hidden.to_dtype(DType::F32)?);
            }
        }
        if wanted.contains(&last_idx) {
            let tap = rms_norm(&hidden, &self.norm, self.rms_norm_eps)?.to_dtype(DType::F32)?;
            captured.insert(last_idx, tap);
        }
        let mut layer_taps = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            layer_taps.push(captured[&idx].clone());
        }
        Ok(PackedTappedSpans {
            layer_taps,
            stacked_bf16_taps: None,
            item_windows,
            total_qo_tokens: total_q,
        })
    }
}

#[cfg(feature = "flash-attn")]
pub struct StatePrefixKv {
    pub prefix_len: usize,
    pub layer_kv: Vec<(Tensor, Tensor)>,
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
