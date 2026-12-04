use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{linear, linear_no_bias, ops, Linear, Module, VarBuilder};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::config::{AccelConfig, JointHeadConfig};
use crate::model::quant::cuda_graph::{is_capture_safe_device, CudaGraphBucketCache};
#[cfg(feature = "cuda")]
use crate::model::quant::fp8_gemm::scalar_mix_rmsnorm_bf16_to_f32;
use crate::model::ultrabert::PackedTappedSpans;
use crate::render::{softmax_f32, QTYPE_SCORE};

const VECTORIZED_SPAN_MAX_LEN: usize = 128;
const VECTORIZED_SPAN_MAX_CELLS: usize = 16384;
const SKEW_PADDING_RATIO: usize = 4;

fn load_scalar_or_len1(vb: &VarBuilder, name: &str) -> Result<f64> {
    let t = vb.get((), name).or_else(|_| vb.get(1, name))?;
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(vals[0] as f64)
}

fn rms_norm_fp32(x: &Tensor, weight: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    if x.dtype() == DType::F32 {
        ops::rms_norm(x, weight, eps)
    } else {
        let xf = x.to_dtype(DType::F32)?;
        ops::rms_norm(&xf, weight, eps)
    }
}

fn l2_normalize_last_dim(x: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    let norm = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    let eps_t = Tensor::full(eps, norm.shape(), x.device())?;
    let denom = norm.maximum(&eps_t)?;
    x.broadcast_div(&denom)
}

struct LayerScalarMix {
    per_type: bool,
    /// Precomputed softmax layer weights: `[3][n_sel]` if `per_type`, else `[1][n_sel]`.
    weights: Vec<Vec<f32>>,
    /// Precomputed gamma scalars: `[3]` if `per_type`, else `[1]`.
    gamma: Vec<f32>,
    norms: Vec<Tensor>,
    /// Pre-stacked `[n_sel, H]` F32 norm weights for fused GPU scalar mix kernel.
    #[allow(dead_code)]
    norms_stacked: Tensor,
    /// Pre-uploaded `[n_sel]` F32 `weights[r][k] * gamma[r]` per row for fused GPU scalar mix.
    #[allow(dead_code)]
    weights_gpu: Vec<Tensor>,
}

impl LayerScalarMix {
    fn load(cfg: &JointHeadConfig, n_sel: usize, vb: VarBuilder) -> Result<Self> {
        let mut norms = Vec::with_capacity(n_sel);
        for i in 0..n_sel {
            norms.push(
                vb.get(cfg.hidden_size, &format!("norms.{i}.weight"))
                    .with_context(|| format!("loading scalar_mix.norms.{i}.weight"))?,
            );
        }

        let (weights, gamma) = if cfg.per_type_scalar_mix {
            let logits_t = vb.get((3, n_sel), "layer_logits")?;
            let logits_2d: Vec<Vec<f32>> = logits_t.to_vec2()?;
            let weights: Vec<Vec<f32>> = logits_2d
                .iter()
                .map(|row| softmax_f32(row).into_iter().map(|v| v as f32).collect())
                .collect();
            let gamma: Vec<f32> = vb.get(3, "gamma")?.to_vec1()?;
            (weights, gamma)
        } else {
            let logits_1d: Vec<f32> = vb.get(n_sel, "layer_logits")?.to_vec1()?;
            let w: Vec<f32> = softmax_f32(&logits_1d)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let gamma: Vec<f32> = vb.get(1, "gamma")?.to_vec1()?;
            (vec![w], gamma)
        };

        let dev = norms[0].device();
        let norms_stacked = Tensor::stack(&norms, 0)?.to_dtype(DType::F32)?.contiguous()?;
        let mut weights_gpu = Vec::with_capacity(weights.len());
        for (r, wrow) in weights.iter().enumerate() {
            let g = gamma[r];
            let scaled: Vec<f32> = wrow.iter().map(|&w| w * g).collect();
            weights_gpu.push(Tensor::from_vec(scaled, n_sel, dev)?);
        }

        Ok(Self {
            per_type: cfg.per_type_scalar_mix,
            weights,
            gamma,
            norms,
            norms_stacked,
            weights_gpu,
        })
    }

    fn mix_item(&self, taps: &[Tensor], q_type_id: usize) -> Result<Tensor> {
        let row_idx = if self.per_type { q_type_id } else { 0 };
        let w = &self.weights[row_idx];
        let g = self.gamma[row_idx];
        let mut acc: Option<Tensor> = None;
        for (i, tap) in taps.iter().enumerate() {
            let normed = rms_norm_fp32(tap, &self.norms[i], 1e-6)?;
            let scaled = (normed * ((w[i] * g) as f64))?;
            acc = Some(match acc {
                None => scaled,
                Some(prev) => (prev + scaled)?,
            });
        }
        acc.context("LayerScalarMix received zero taps")
    }

    /// Vectorized mix over packed `[total_qo_tokens, H]` FP32 taps for all items in a batch.
    /// Runs `O(n_sel)` fused kernels instead of `O(B * n_sel)`.
    fn mix_packed(&self, packed: &PackedTappedSpans, q_types: &[usize]) -> Result<Tensor> {
        let uniform_row = if !self.per_type {
            Some(0usize)
        } else if let Some(&first_qt) = q_types.first() {
            if q_types.iter().all(|&qt| qt == first_qt) {
                Some(first_qt)
            } else {
                None
            }
        } else {
            Some(0usize)
        };

        #[cfg(feature = "cuda")]
        if let Some(ref stacked_bf16) = packed.stacked_bf16_taps {
            if stacked_bf16.device().is_cuda() {
                if packed.item_windows.len() == 1 {
                    let (_, w_start, w_len) = packed.item_windows[0];
                    let row_idx = if self.per_type {
                        q_types.first().copied().unwrap_or(0)
                    } else {
                        0
                    };
                    return scalar_mix_rmsnorm_bf16_to_f32(
                        stacked_bf16,
                        &self.norms_stacked,
                        &self.weights_gpu[row_idx],
                        w_start,
                        w_len,
                        1e-6,
                    );
                }
                if let Some(row_idx) = uniform_row {
                    let cap = stacked_bf16.dim(1)?;
                    if packed.total_qo_tokens > 0
                        && packed.total_qo_tokens <= cap
                        && packed
                            .item_windows
                            .iter()
                            .all(|&(off, _, len)| off + len <= packed.total_qo_tokens)
                    {
                        return scalar_mix_rmsnorm_bf16_to_f32(
                            stacked_bf16,
                            &self.norms_stacked,
                            &self.weights_gpu[row_idx],
                            0,
                            packed.total_qo_tokens,
                            1e-6,
                        );
                    }
                }
            }
        }
        let t_qo = packed.total_qo_tokens;
        if t_qo == 0 {
            if let Some(first) = packed.layer_taps.first() {
                return Ok(first.clone());
            }
            if let Some(ref stacked_bf16) = packed.stacked_bf16_taps {
                return Ok(Tensor::zeros(
                    (0, stacked_bf16.dim(2)?),
                    DType::F32,
                    stacked_bf16.device(),
                )?);
            }
            bail!("LayerScalarMix received zero taps");
        }

        let stacked_slices: Vec<Tensor>;
        let taps: &[Tensor] = if !packed.layer_taps.is_empty() {
            &packed.layer_taps
        } else if let Some(ref stacked_bf16) = packed.stacked_bf16_taps {
            let n = stacked_bf16.dim(0)?;
            stacked_slices = (0..n)
                .map(|i| stacked_bf16.i(i)?.narrow(0, 0, t_qo))
                .collect::<candle_core::Result<Vec<_>>>()?;
            &stacked_slices
        } else {
            &[]
        };
        let n_sel = taps.len();
        if n_sel == 0 {
            bail!("LayerScalarMix received zero taps");
        }

        if let Some(row_idx) = uniform_row {
            let w = &self.weights[row_idx];
            let g = self.gamma[row_idx];
            let mut acc: Option<Tensor> = None;
            for (i, tap) in taps.iter().enumerate() {
                let normed = rms_norm_fp32(tap, &self.norms[i], 1e-6)?;
                let scaled = (normed * ((w[i] * g) as f64))?;
                acc = Some(match acc {
                    None => scaled,
                    Some(prev) => (prev + scaled)?,
                });
            }
            return acc.context("LayerScalarMix received zero taps");
        }

        // Mixed q_types across the batch: upload [n_sel, total_qo_tokens] per-token weights once.
        let dev = taps[0].device();
        let mut wg_all = vec![0.0_f32; n_sel * t_qo];
        for i in 0..n_sel {
            let row_slice = &mut wg_all[i * t_qo..(i + 1) * t_qo];
            for (b, &(off, _, w_len)) in packed.item_windows.iter().enumerate() {
                let row_idx = q_types[b];
                let val = self.weights[row_idx][i] * self.gamma[row_idx];
                if off + w_len <= t_qo {
                    row_slice[off..off + w_len].fill(val);
                }
            }
        }
        let wg_t = Tensor::from_vec(wg_all, (n_sel, t_qo), dev)?;

        let mut acc: Option<Tensor> = None;
        for (i, tap) in taps.iter().enumerate() {
            let normed = rms_norm_fp32(tap, &self.norms[i], 1e-6)?;
            let wi = wg_t.i(i)?.unsqueeze(1)?;
            let scaled = normed.broadcast_mul(&wi)?;
            acc = Some(match acc {
                None => scaled,
                Some(prev) => (prev + scaled)?,
            });
        }
        acc.context("LayerScalarMix received zero taps")
    }
}

struct AttentiveSpanPool {
    q_query: Tensor,  // [H, 1]
    o_query: Tensor,  // [H, 1]
    qo_query: Tensor, // [H, 2] fused query matrix for batched packed scoring
    hidden_size: usize,
    scale: f64,
}

impl AttentiveSpanPool {
    fn load(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let q_query = vb.get(hidden_size, "q_query")?.unsqueeze(1)?;
        let o_query = vb.get(hidden_size, "o_query")?.unsqueeze(1)?;
        let qo_query = Tensor::cat(&[&q_query, &o_query], 1)?.contiguous()?;
        Ok(Self {
            q_query,
            o_query,
            qo_query,
            hidden_size,
            scale: 1.0 / (hidden_size as f64).sqrt(),
        })
    }

    fn pool_spans(
        &self,
        hidden: &Tensor, // [L, H] F32
        spans: &[(usize, usize)],
        role_is_q: bool,
        window_offset: usize,
    ) -> Result<Tensor> {
        let (seq_len, hidden_dim) = hidden.dims2()?;
        if spans.is_empty() {
            return Ok(Tensor::zeros((0, hidden_dim), DType::F32, hidden.device())?);
        }
        let query = if role_is_q {
            &self.q_query
        } else {
            &self.o_query
        };
        let mut pooled: Vec<Tensor> = Vec::with_capacity(spans.len());
        for &(raw_s, raw_e) in spans {
            let s = raw_s.saturating_sub(window_offset).min(seq_len);
            let e = raw_e.saturating_sub(window_offset).min(seq_len);
            if e <= s {
                pooled.push(Tensor::zeros(self.hidden_size, DType::F32, hidden.device())?);
                continue;
            }
            let seg = hidden.narrow(0, s, e - s)?.contiguous()?; // [S, H]
            let scores = (seg.matmul(query)?.squeeze(1)? * self.scale)?; // [S]
            let attn = ops::softmax_last_dim(&scores)?.unsqueeze(0)?; // [1, S]
            let vec = attn.matmul(&seg)?.squeeze(0)?; // [H]
            pooled.push(vec);
        }
        Ok(Tensor::stack(&pooled, 0)?)
    }

    fn pool_indexed_spans_dense(
        &self,
        mixed: &Tensor,        // [T_qo, H] F32
        token_scores: &Tensor, // [T_qo] F32
        spans_abs: &[(usize, usize)],
        max_len: usize,
    ) -> Result<Tensor> {
        let n_spans = spans_abs.len();
        let dev = mixed.device();
        let total_cells = n_spans * max_len;
        let mut gather_idx = vec![0u32; total_cells];
        let mut add_mask = vec![-1e9_f32; total_cells];
        let mut valid_span = vec![1.0_f32; n_spans];
        let mut any_empty = false;

        for (i, &(s, e)) in spans_abs.iter().enumerate() {
            let len = e.saturating_sub(s);
            let row_off = i * max_len;
            if len == 0 {
                any_empty = true;
                valid_span[i] = 0.0;
                // Keep slot 0 unmasked so softmax produces finite weights, then zero the row.
                add_mask[row_off] = 0.0;
            } else {
                for t in 0..len {
                    gather_idx[row_off + t] = (s + t) as u32;
                    add_mask[row_off + t] = 0.0;
                }
            }
        }

        let idx_t = Tensor::from_vec(gather_idx, total_cells, dev)?;
        let mask_t = Tensor::from_vec(add_mask, (n_spans, max_len), dev)?;
        let gathered_scores = token_scores
            .index_select(&idx_t, 0)?
            .reshape((n_spans, max_len))?;
        let attn = ops::softmax_last_dim(&(gathered_scores + mask_t)?)?.unsqueeze(1)?; // [N, 1, L]
        let gathered_h = mixed
            .index_select(&idx_t, 0)?
            .reshape((n_spans, max_len, self.hidden_size))?;
        let mut pooled = attn.matmul(&gathered_h)?.squeeze(1)?; // [N, H]
        if any_empty {
            let vm = Tensor::from_vec(valid_span, (n_spans, 1), dev)?;
            pooled = pooled.broadcast_mul(&vm)?;
        }
        Ok(pooled)
    }

    fn pool_indexed_spans_chunked(
        &self,
        mixed: &Tensor,
        token_scores: &Tensor,
        spans_abs: &[(usize, usize)],
        max_len: usize,
    ) -> Result<Tensor> {
        let dev = mixed.device();
        if spans_abs.is_empty() {
            return Ok(Tensor::zeros((0, self.hidden_size), DType::F32, dev)?);
        }
        if max_len == 0 {
            return Ok(Tensor::zeros((spans_abs.len(), self.hidden_size), DType::F32, dev)?);
        }
        if spans_abs.len() * max_len <= VECTORIZED_SPAN_MAX_CELLS {
            return self.pool_indexed_spans_dense(mixed, token_scores, spans_abs, max_len);
        }
        let chunk_size = (VECTORIZED_SPAN_MAX_CELLS / max_len).max(1);
        let mut chunks = Vec::new();
        for chunk in spans_abs.chunks(chunk_size) {
            let c_max = chunk
                .iter()
                .map(|&(s, e)| e.saturating_sub(s))
                .max()
                .unwrap_or(0);
            if c_max == 0 {
                chunks.push(Tensor::zeros((chunk.len(), self.hidden_size), DType::F32, dev)?);
            } else {
                chunks.push(self.pool_indexed_spans_dense(mixed, token_scores, chunk, c_max)?);
            }
        }
        Ok(Tensor::cat(&chunks, 0)?)
    }

    fn pool_indexed_spans_serial(
        &self,
        mixed: &Tensor,
        token_scores: &Tensor,
        spans_abs: &[(usize, usize)],
    ) -> Result<Tensor> {
        let dev = mixed.device();
        let mut pooled: Vec<Tensor> = Vec::with_capacity(spans_abs.len());
        for &(s, e) in spans_abs {
            if e <= s {
                pooled.push(Tensor::zeros(self.hidden_size, DType::F32, dev)?);
                continue;
            }
            let sc = token_scores.narrow(0, s, e - s)?;
            let attn = ops::softmax_last_dim(&sc)?.unsqueeze(0)?; // [1, S]
            let seg = mixed.narrow(0, s, e - s)?.contiguous()?; // [S, H]
            pooled.push(attn.matmul(&seg)?.squeeze(0)?);
        }
        Ok(Tensor::stack(&pooled, 0)?)
    }

    fn pool_indexed_spans(
        &self,
        mixed: &Tensor,        // [T_qo, H] F32
        token_scores: &Tensor, // [T_qo] F32
        spans_abs: &[(usize, usize)],
    ) -> Result<Tensor> {
        let n_spans = spans_abs.len();
        let dev = mixed.device();
        if n_spans == 0 {
            return Ok(Tensor::zeros((0, self.hidden_size), DType::F32, dev)?);
        }
        let t_qo = mixed.dim(0)?;
        let mut max_len = 0usize;
        let mut sum_len = 0usize;
        for &(s, e) in spans_abs {
            let len = e.saturating_sub(s);
            max_len = max_len.max(len);
            sum_len += len;
        }
        if max_len == 0 || t_qo == 0 {
            return Ok(Tensor::zeros((n_spans, self.hidden_size), DType::F32, dev)?);
        }

        let is_skewed = n_spans > 1 && (n_spans * max_len) > SKEW_PADDING_RATIO * sum_len.max(1);
        if !is_skewed
            && max_len <= VECTORIZED_SPAN_MAX_LEN
            && n_spans * max_len <= VECTORIZED_SPAN_MAX_CELLS
        {
            return self.pool_indexed_spans_dense(mixed, token_scores, spans_abs, max_len);
        }

        // Bucketed / outlier-split pooling: separate short spans from 1-2 giant outlier spans
        // so one unusually long option never forces tiny options into large padding or serial loops.
        let mean_len = (sum_len / n_spans).max(1);
        let short_cap = (mean_len * 2).clamp(8, VECTORIZED_SPAN_MAX_LEN);

        let mut short_spans = Vec::with_capacity(n_spans);
        let mut outlier_spans = Vec::new();
        let mut slot_map: Vec<(bool, usize)> = Vec::with_capacity(n_spans);
        let mut max_short_len = 0usize;

        for &(s, e) in spans_abs {
            let len = e.saturating_sub(s);
            if len <= short_cap {
                let idx = short_spans.len();
                short_spans.push((s, e));
                max_short_len = max_short_len.max(len);
                slot_map.push((true, idx));
            } else {
                let idx = outlier_spans.len();
                outlier_spans.push((s, e));
                slot_map.push((false, idx));
            }
        }

        if outlier_spans.is_empty() {
            return self.pool_indexed_spans_chunked(mixed, token_scores, &short_spans, max_short_len);
        }
        if short_spans.is_empty() {
            return self.pool_indexed_spans_serial(mixed, token_scores, &outlier_spans);
        }

        let short_pooled =
            self.pool_indexed_spans_chunked(mixed, token_scores, &short_spans, max_short_len)?;
        let outlier_pooled =
            self.pool_indexed_spans_serial(mixed, token_scores, &outlier_spans)?;

        let n_short = short_spans.len();
        let combined = Tensor::cat(&[short_pooled, outlier_pooled], 0)?;
        let perm: Vec<u32> = slot_map
            .into_iter()
            .map(|(is_short, idx)| {
                if is_short {
                    idx as u32
                } else {
                    (n_short + idx) as u32
                }
            })
            .collect();
        let perm_t = Tensor::from_vec(perm, n_spans, dev)?;
        Ok(combined.index_select(&perm_t, 0)?)
    }

    fn pool_packed_batch(
        &self,
        mixed: &Tensor,
        item_windows: &[(usize, usize, usize)],
        q_spans: &[(usize, usize)],
        o_spans_list: &[Vec<(usize, usize)>],
    ) -> Result<(Tensor, Tensor, Tensor, Vec<usize>)> {
        let q_cnt = item_windows.len();
        let dev = mixed.device();
        let k_list: Vec<usize> = o_spans_list.iter().map(|v| v.len()).collect();
        let max_k = k_list.iter().copied().max().unwrap_or(1).max(1);

        let t_qo = mixed.dim(0)?;
        if t_qo == 0 {
            let q_vecs = Tensor::zeros((q_cnt, self.hidden_size), DType::F32, dev)?;
            let o_vecs = Tensor::zeros((q_cnt, max_k, self.hidden_size), DType::F32, dev)?;
            let mut opt_mask_vals = vec![0.0f32; q_cnt * max_k];
            for (b, &k_i) in k_list.iter().enumerate() {
                for j in 0..k_i {
                    opt_mask_vals[b * max_k + j] = 1.0;
                }
            }
            let opt_mask = Tensor::from_vec(opt_mask_vals, (q_cnt, max_k), dev)?;
            return Ok((q_vecs, o_vecs, opt_mask, k_list));
        }

        // Single fused GEMM computes both Q and O token attention scores for the entire batch
        let qo_scores = (mixed.matmul(&self.qo_query)? * self.scale)?; // [T_qo, 2]
        let q_scores = qo_scores.i((.., 0))?.contiguous()?;
        let o_scores = qo_scores.i((.., 1))?.contiguous()?;

        if q_cnt == 1 {
            let (packed_off, w_start, w_len) = item_windows[0];
            let (qs_raw, qe_raw) = q_spans[0];
            let qs = qs_raw.saturating_sub(w_start).min(w_len);
            let qe = qe_raw.saturating_sub(w_start).min(w_len);
            let q_vecs = if qe > qs {
                let s = packed_off + qs;
                let len = qe - qs;
                let seg = mixed.narrow(0, s, len)?;
                let sc = q_scores.narrow(0, s, len)?;
                let attn = ops::softmax_last_dim(&sc)?.unsqueeze(0)?;
                attn.matmul(&seg)?
            } else {
                Tensor::zeros((1, self.hidden_size), DType::F32, dev)?
            };
            let k_i = k_list[0];
            let mut o_spans_abs = Vec::with_capacity(max_k);
            for j in 0..max_k {
                if j < k_i {
                    let (os_raw, oe_raw) = o_spans_list[0][j];
                    let os = os_raw.saturating_sub(w_start).min(w_len);
                    let oe = oe_raw.saturating_sub(w_start).min(w_len);
                    if oe > os {
                        o_spans_abs.push((packed_off + os, packed_off + oe));
                    } else {
                        o_spans_abs.push((0, 0));
                    }
                } else {
                    o_spans_abs.push((0, 0));
                }
            }
            let o_vecs = self
                .pool_indexed_spans(mixed, &o_scores, &o_spans_abs)?
                .reshape((1, max_k, self.hidden_size))?;
            let opt_mask = Tensor::ones((1, max_k), DType::F32, dev)?;
            return Ok((q_vecs, o_vecs, opt_mask, k_list));
        }

        let mut q_spans_abs = Vec::with_capacity(q_cnt);
        let mut o_spans_abs = Vec::with_capacity(q_cnt * max_k);
        let mut opt_mask_vals = vec![0.0f32; q_cnt * max_k];

        for b in 0..q_cnt {
            let (packed_off, w_start, w_len) = item_windows[b];
            let (qs_raw, qe_raw) = q_spans[b];
            let qs = qs_raw.saturating_sub(w_start).min(w_len);
            let qe = qe_raw.saturating_sub(w_start).min(w_len);
            if qe > qs {
                q_spans_abs.push((packed_off + qs, packed_off + qe));
            } else {
                q_spans_abs.push((0, 0));
            }

            let k_i = k_list[b];
            for j in 0..max_k {
                if j < k_i {
                    opt_mask_vals[b * max_k + j] = 1.0;
                    let (os_raw, oe_raw) = o_spans_list[b][j];
                    let os = os_raw.saturating_sub(w_start).min(w_len);
                    let oe = oe_raw.saturating_sub(w_start).min(w_len);
                    if oe > os {
                        o_spans_abs.push((packed_off + os, packed_off + oe));
                    } else {
                        o_spans_abs.push((0, 0));
                    }
                } else {
                    o_spans_abs.push((0, 0));
                }
            }
        }

        let q_vecs = self.pool_indexed_spans(mixed, &q_scores, &q_spans_abs)?; // [Q, H]
        let o_vecs = self
            .pool_indexed_spans(mixed, &o_scores, &o_spans_abs)?
            .reshape((q_cnt, max_k, self.hidden_size))?; // [Q, max_k, H]
        let opt_mask = Tensor::from_vec(opt_mask_vals, (q_cnt, max_k), dev)?;

        Ok((q_vecs, o_vecs, opt_mask, k_list))
    }
}

struct SetAttentionBlock {
    norm1: Tensor,
    qkv: Linear,
    out_proj: Linear,
    norm2: Tensor,
    ffn_in: Linear,
    ffn_out: Linear,
    width: usize,
    num_heads: usize,
    head_dim: usize,
}

impl SetAttentionBlock {
    fn load(width: usize, num_heads: usize, ffn_dim: usize, vb: VarBuilder) -> Result<Self> {
        if width % num_heads != 0 {
            bail!("SAB width ({width}) must be divisible by num_heads ({num_heads})");
        }
        Ok(Self {
            norm1: vb.get(width, "norm1.weight")?,
            qkv: linear_no_bias(width, 3 * width, vb.pp("qkv"))?,
            out_proj: linear_no_bias(width, width, vb.pp("out_proj"))?,
            norm2: vb.get(width, "norm2.weight")?,
            ffn_in: linear_no_bias(width, ffn_dim, vb.pp("ffn_in"))?,
            ffn_out: linear_no_bias(ffn_dim, width, vb.pp("ffn_out"))?,
            width,
            num_heads,
            head_dim: width / num_heads,
        })
    }

    fn forward(
        &self,
        x: &Tensor,          // [Q, K, W] F32
        opt_mask_f32: &Tensor, // [Q, K] F32 (1.0 valid, 0.0 padded)
    ) -> Result<Tensor> {
        let (q_cnt, k_cnt, _w) = x.dims3()?;
        let h = rms_norm_fp32(x, &self.norm1, 1e-6)?;
        let qkv = self
            .qkv
            .forward(&h)?
            .reshape((q_cnt, k_cnt, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;

        // Additive mask: 0.0 for valid keys, -1e9 for masked keys
        let key_mask = opt_mask_f32.unsqueeze(1)?.unsqueeze(1)?; // [Q, 1, 1, K]
        let neg_inf = ((1.0 - &key_mask)? * (-1e9f64))?;
        let masked_scores = scores.broadcast_add(&neg_inf)?;
        let probs = ops::softmax_last_dim(&masked_scores)?.broadcast_mul(&key_mask)?;

        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((q_cnt, k_cnt, self.width))?;
        let xf = (x + self.out_proj.forward(&ctx)?)?;

        let ffn_h = self
            .ffn_in
            .forward(&rms_norm_fp32(&xf, &self.norm2, 1e-6)?)?
            .gelu_erf()?;
        let xf = (xf + self.ffn_out.forward(&ffn_h)?)?;
        Ok(xf.broadcast_mul(&opt_mask_f32.unsqueeze(D::Minus1)?)?)
    }
}

struct HeadGraphStatic {
    opt_mask: Tensor,
    rank_emb: Option<Tensor>,
    scale_t: Tensor,
    gate_t: Tensor,
}

pub struct HybridSetAttentionHead {
    scalar_mix: Option<LayerScalarMix>,
    span_pool: AttentiveSpanPool,
    q_proj: Linear,
    o_proj: Linear,
    rank_l0: Linear,
    rank_l2: Linear,
    rank_gate: f64,
    sab: SetAttentionBlock,
    lin_norm: Tensor,
    lin_readout: Linear,
    log_scale: Vec<f32>,
    card_slope: Vec<f32>,
    lin_gate: Vec<f32>,
    head_graph_cache: Mutex<CudaGraphBucketCache<(usize, usize)>>,
    head_static_cache: Mutex<HashMap<(usize, usize), Arc<HeadGraphStatic>>>,
    cuda_graph_enabled: bool,
    pub selected_indices: Vec<usize>,
    pub hidden_size: usize,
    pub device: Device,
}

pub struct HeadBatchOutputs {
    pub logits_2d: Tensor, // [Q, max_k] F32
    pub q_vecs: Tensor,    // [Q, H] F32
    pub o_vecs: Tensor,    // [Q, max_k, H] F32
    pub opt_mask: Tensor,  // [Q, max_k] F32 (1.0 valid, 0.0 padded)
    pub k_list: Vec<usize>,
}

impl HybridSetAttentionHead {
    pub fn load(cfg: &JointHeadConfig, vb: VarBuilder, device: &Device) -> Result<Self> {
        if cfg.kind != "hybrid_sab" {
            bail!(
                "Only 'hybrid_sab' head is supported by herb-serve; got kind={:?}",
                cfg.kind
            );
        }
        let selected_indices = cfg.selected_indices();
        let scalar_mix = if cfg.use_scalar_mix {
            Some(
                LayerScalarMix::load(cfg, selected_indices.len(), vb.pp("scalar_mix"))
                    .context("loading scalar_mix")?,
            )
        } else {
            None
        };
        let span_pool = AttentiveSpanPool::load(cfg.hidden_size, vb.pp("span_pool"))
            .context("loading span_pool")?;
        let q_proj = linear_no_bias(cfg.hidden_size, cfg.width, vb.pp("q_proj"))?;
        let o_proj = linear_no_bias(cfg.hidden_size, cfg.width, vb.pp("o_proj"))?;

        let rank_l0 = linear(2, cfg.width / 2, vb.pp("rank_mlp.0"))?;
        let rank_l2 = linear(cfg.width / 2, cfg.width, vb.pp("rank_mlp.2"))?;
        let rank_gate = load_scalar_or_len1(&vb, "rank_gate")?;

        let sab = SetAttentionBlock::load(cfg.width, cfg.sab_heads, cfg.sab_ffn, vb.pp("sab"))
            .context("loading sab")?;
        let lin_norm = vb.get(cfg.width, "lin_norm.weight")?;
        let lin_readout = linear_no_bias(cfg.width, 1, vb.pp("lin_readout"))?;

        let log_scale: Vec<f32> = vb.get(3, "log_scale")?.to_vec1()?;
        let card_slope: Vec<f32> = vb.get(3, "card_slope")?.to_vec1()?;
        let lin_gate: Vec<f32> = vb.get(3, "lin_gate")?.to_vec1()?;

        let accel = AccelConfig::from_env();
        let cuda_graph_enabled = accel.cuda_graph && device.is_cuda() && is_capture_safe_device(device);

        Ok(Self {
            scalar_mix,
            span_pool,
            q_proj,
            o_proj,
            rank_l0,
            rank_l2,
            rank_gate,
            sab,
            lin_norm,
            lin_readout,
            log_scale,
            card_slope,
            lin_gate,
            head_graph_cache: Mutex::new(CudaGraphBucketCache::new(32)),
            head_static_cache: Mutex::new(HashMap::new()),
            cuda_graph_enabled,
            selected_indices,
            hidden_size: cfg.hidden_size,
            device: device.clone(),
        })
    }

    fn head_static_for(&self, q_type: usize, max_k: usize) -> Result<Arc<HeadGraphStatic>> {
        let mut guard = self
            .head_static_cache
            .lock()
            .map_err(|e| anyhow::anyhow!("head_static_cache poisoned: {e}"))?;
        if let Some(hit) = guard.get(&(q_type, max_k)) {
            return Ok(hit.clone());
        }
        let opt_mask = Tensor::ones((1, max_k), DType::F32, &self.device)?;
        let rank_emb = if q_type == QTYPE_SCORE {
            let k_f = max_k.max(1) as f32;
            let denom = (k_f - 1.0).max(1.0);
            let inv_k = 1.0 / k_f;
            let mut rf = Vec::with_capacity(max_k * 2);
            for j in 0..max_k {
                rf.push(((j as f32) / denom).clamp(0.0, 1.0));
                rf.push(inv_k);
            }
            let rf_t = Tensor::from_vec(rf, (1, max_k, 2), &self.device)?;
            let rank_h = self.rank_l0.forward(&rf_t)?.gelu_erf()?;
            Some((self.rank_l2.forward(&rank_h)? * self.rank_gate)?.contiguous()?)
        } else {
            None
        };
        let max_log_s = 100.0f32.ln();
        let k_f = max_k.max(2) as f32;
        let log_k_ratio = (k_f / 2.0).ln();
        let raw_log_s =
            (self.log_scale[q_type] + self.card_slope[q_type] * log_k_ratio).clamp(0.0, max_log_s);
        let scale_t = Tensor::from_vec(vec![raw_log_s.exp()], (1, 1), &self.device)?;
        let gate_t = Tensor::from_vec(vec![self.lin_gate[q_type]], (1, 1), &self.device)?;
        let arc = Arc::new(HeadGraphStatic {
            opt_mask,
            rank_emb,
            scale_t,
            gate_t,
        });
        guard.insert((q_type, max_k), arc.clone());
        Ok(arc)
    }

    fn extract_logits_list(out_batch: &HeadBatchOutputs) -> Result<Vec<Vec<f32>>> {
        let logits_2d: Vec<Vec<f32>> = out_batch.logits_2d.to_vec2()?;
        let mut out = Vec::with_capacity(out_batch.k_list.len());
        for (b, row) in logits_2d.into_iter().enumerate() {
            out.push(row[..out_batch.k_list[b]].to_vec());
        }
        Ok(out)
    }

    pub fn score_tapped_batch(
        &self,
        item_taps: &[(usize, Vec<Tensor>)],
        q_spans: &[(usize, usize)],
        o_spans_list: &[Vec<(usize, usize)>],
        q_types: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        if item_taps.is_empty() {
            return Ok(Vec::new());
        }
        let out_batch = self.score_tapped_batch_with_vecs(item_taps, q_spans, o_spans_list, q_types)?;
        Self::extract_logits_list(&out_batch)
    }

    /// Batched hot-path scoring directly from [`PackedTappedSpans`].
    pub fn score_packed_batch(
        &self,
        packed: &PackedTappedSpans,
        q_spans: &[(usize, usize)],
        o_spans_list: &[Vec<(usize, usize)>],
        q_types: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        if packed.item_windows.is_empty() {
            return Ok(Vec::new());
        }
        let out_batch = self.score_packed_batch_with_vecs(packed, q_spans, o_spans_list, q_types)?;
        Self::extract_logits_list(&out_batch)
    }

    /// Batched hot-path scoring directly from `PackedTappedSpans`.
    pub fn score_packed_batch_with_vecs(
        &self,
        packed: &PackedTappedSpans,
        q_spans: &[(usize, usize)],
        o_spans_list: &[Vec<(usize, usize)>],
        q_types: &[usize],
    ) -> Result<HeadBatchOutputs> {
        let mixed = match &self.scalar_mix {
            Some(sm) => sm.mix_packed(packed, q_types)?,
            None => {
                if let Some(ref stacked) = packed.stacked_bf16_taps {
                    let n_taps = stacked.dim(0)?;
                    let (start, len) = if packed.item_windows.len() == 1 {
                        let (_, ws, wl) = packed.item_windows[0];
                        (ws, wl)
                    } else {
                        (0, packed.total_qo_tokens)
                    };
                    stacked
                        .i(n_taps - 1)?
                        .narrow(0, start, len)?
                        .contiguous()?
                        .to_dtype(DType::F32)?
                } else {
                    packed
                        .layer_taps
                        .last()
                        .context("missing last hidden tap")?
                        .to_dtype(DType::F32)?
                }
            }
        };
        let (q_vecs, o_vecs, opt_mask, k_list) =
            self.span_pool
                .pool_packed_batch(&mixed, &packed.item_windows, q_spans, o_spans_list)?;
        self.score_pooled_vecs(q_vecs, o_vecs, opt_mask, k_list, q_types)
    }

    pub fn score_tapped_batch_with_vecs(
        &self,
        item_taps: &[(usize, Vec<Tensor>)],
        q_spans: &[(usize, usize)],
        o_spans_list: &[Vec<(usize, usize)>],
        q_types: &[usize],
    ) -> Result<HeadBatchOutputs> {
        let q_cnt = item_taps.len();
        let mut q_vecs_list: Vec<Tensor> = Vec::with_capacity(q_cnt);
        let mut o_vecs_list: Vec<Tensor> = Vec::with_capacity(q_cnt);
        let mut k_list: Vec<usize> = Vec::with_capacity(q_cnt);

        for b in 0..q_cnt {
            let (window_offset, ref taps) = item_taps[b];
            let hidden = match &self.scalar_mix {
                Some(sm) => sm.mix_item(taps, q_types[b])?,
                None => taps
                    .last()
                    .context("missing last hidden tap")?
                    .to_dtype(DType::F32)?,
            };
            let qv = self
                .span_pool
                .pool_spans(&hidden, &[q_spans[b]], true, window_offset)?
                .squeeze(0)?;
            let ov = self
                .span_pool
                .pool_spans(&hidden, &o_spans_list[b], false, window_offset)?;
            q_vecs_list.push(qv);
            o_vecs_list.push(ov);
            k_list.push(o_spans_list[b].len());
        }

        let max_k = k_list.iter().copied().max().unwrap_or(1).max(1);
        let q_vecs = Tensor::stack(&q_vecs_list, 0)?; // [Q, H]

        let mut padded_o: Vec<Tensor> = Vec::with_capacity(q_cnt);
        let mut opt_mask_vals = vec![0.0f32; q_cnt * max_k];
        for (b, ov) in o_vecs_list.into_iter().enumerate() {
            let k_i = k_list[b];
            for j in 0..k_i {
                opt_mask_vals[b * max_k + j] = 1.0;
            }
            if k_i == max_k {
                padded_o.push(ov);
            } else {
                let pad = Tensor::zeros((max_k - k_i, self.hidden_size), DType::F32, &self.device)?;
                padded_o.push(Tensor::cat(&[ov, pad], 0)?);
            }
        }
        let o_vecs = Tensor::stack(&padded_o, 0)?; // [Q, max_k, H]
        let opt_mask = Tensor::from_vec(opt_mask_vals, (q_cnt, max_k), &self.device)?;

        self.score_pooled_vecs(q_vecs, o_vecs, opt_mask, k_list, q_types)
    }

    fn score_pooled_vecs(
        &self,
        q_vecs: Tensor,
        o_vecs: Tensor,
        opt_mask: Tensor,
        k_list: Vec<usize>,
        q_types: &[usize],
    ) -> Result<HeadBatchOutputs> {
        let q_cnt = k_list.len();
        let max_k = o_vecs.dim(1)?;

        if self.cuda_graph_enabled && q_cnt == 1 && k_list[0] == max_k && max_k > 0 {
            let qt = q_types[0];
            let st = self.head_static_for(qt, max_k)?;
            let logits_2d = {
                let mut cache = self
                    .head_graph_cache
                    .lock()
                    .map_err(|e| anyhow::anyhow!("head_graph_cache poisoned: {e}"))?;
                cache.run_or_capture_pair((qt, max_k), &q_vecs, &o_vecs, |qv, ov| {
                    let qf = self.q_proj.forward(qv)?;
                    let mut of = self.o_proj.forward(ov)?;
                    if let Some(ref remb) = st.rank_emb {
                        of = (of + remb)?;
                    }
                    let o_tilde = self.sab.forward(&of, &st.opt_mask)?;
                    let q_hat = l2_normalize_last_dim(&qf, 1e-6)?;
                    let o_hat = l2_normalize_last_dim(&o_tilde, 1e-6)?;
                    let cos_sim = q_hat.unsqueeze(1)?.broadcast_mul(&o_hat)?.sum(D::Minus1)?;
                    let lin_term = self
                        .lin_readout
                        .forward(&rms_norm_fp32(&o_tilde, &self.lin_norm, 1e-6)?)?
                        .squeeze(D::Minus1)?;
                    Ok((cos_sim.broadcast_mul(&st.scale_t)? + lin_term.broadcast_mul(&st.gate_t)?)?)
                })?
            };
            return Ok(HeadBatchOutputs {
                logits_2d,
                q_vecs,
                o_vecs,
                opt_mask,
                k_list,
            });
        }

        let qf = self.q_proj.forward(&q_vecs)?; // [Q, W]
        let mut of = self.o_proj.forward(&o_vecs)?; // [Q, max_k, W]

        // Score-gated rank embedding
        let mut rank_feats = Vec::with_capacity(q_cnt * max_k * 2);
        let mut score_mask = vec![0.0f32; q_cnt * max_k];
        let mut any_score = false;
        for b in 0..q_cnt {
            let k_f = (k_list[b].max(1)) as f32;
            let denom = (k_f - 1.0).max(1.0);
            let inv_k = 1.0 / k_f;
            let is_score = q_types[b] == QTYPE_SCORE;
            if is_score {
                any_score = true;
            }
            for j in 0..max_k {
                let norm_rank = ((j as f32) / denom).clamp(0.0, 1.0);
                rank_feats.push(norm_rank);
                rank_feats.push(inv_k);
                if is_score && j < k_list[b] {
                    score_mask[b * max_k + j] = 1.0;
                }
            }
        }
        if any_score {
            let rf_t = Tensor::from_vec(rank_feats, (q_cnt, max_k, 2), &self.device)?;
            let rank_h = self.rank_l0.forward(&rf_t)?.gelu_erf()?;
            let rank_emb = (self.rank_l2.forward(&rank_h)? * self.rank_gate)?;
            let sm_t = Tensor::from_vec(score_mask, (q_cnt, max_k, 1), &self.device)?;
            of = (of + rank_emb.broadcast_mul(&sm_t)?)?;
        }

        let o_tilde = self.sab.forward(&of, &opt_mask)?; // [Q, max_k, W]

        let q_hat = l2_normalize_last_dim(&qf, 1e-6)?; // [Q, W]
        let o_hat = l2_normalize_last_dim(&o_tilde, 1e-6)?; // [Q, max_k, W]
        let cos_sim = q_hat.unsqueeze(1)?.broadcast_mul(&o_hat)?.sum(D::Minus1)?; // [Q, max_k]

        let max_log_s = 100.0f32.ln();
        let mut scale_vals = Vec::with_capacity(q_cnt);
        let mut gate_vals = Vec::with_capacity(q_cnt);
        for b in 0..q_cnt {
            let qt = q_types[b];
            let k_f = (k_list[b].max(2)) as f32;
            let log_k_ratio = (k_f / 2.0).ln();
            let raw_log_s = (self.log_scale[qt] + self.card_slope[qt] * log_k_ratio)
                .clamp(0.0, max_log_s);
            scale_vals.push(raw_log_s.exp());
            gate_vals.push(self.lin_gate[qt]);
        }
        let scale_t = Tensor::from_vec(scale_vals, (q_cnt, 1), &self.device)?;
        let gate_t = Tensor::from_vec(gate_vals, (q_cnt, 1), &self.device)?;

        let lin_term = self
            .lin_readout
            .forward(&rms_norm_fp32(&o_tilde, &self.lin_norm, 1e-6)?)?
            .squeeze(D::Minus1)?; // [Q, max_k]

        let logits_2d = (cos_sim.broadcast_mul(&scale_t)? + lin_term.broadcast_mul(&gate_t)?)?;
        Ok(HeadBatchOutputs {
            logits_2d,
            q_vecs,
            o_vecs,
            opt_mask,
            k_list,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{QTYPE_CHOICE, QTYPE_NOUL, QTYPE_SCORE};

    fn make_vec(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as f32) * 0.37 + seed) * 1.13).sin() * 0.7)
            .collect()
    }

    #[test]
    fn packed_scalar_mix_and_span_pool_match_reference() -> Result<()> {
        let dev = Device::Cpu;
        let h = 16usize;
        let n_sel = 4usize;

        let norms: Vec<Tensor> = (0..n_sel)
            .map(|i| {
                Tensor::from_vec(
                    (0..h).map(|j| 0.8 + 0.05 * ((i + j) as f32)).collect(),
                    h,
                    &dev,
                )
            })
            .collect::<candle_core::Result<_>>()?;
        let weights = vec![
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.40, 0.30, 0.20, 0.10],
            vec![0.25, 0.25, 0.25, 0.25],
        ];
        let gamma = vec![1.15f32, 0.85, 1.35];
        let norms_stacked = Tensor::stack(&norms, 0)?.contiguous()?;
        let weights_gpu: Vec<Tensor> = weights
            .iter()
            .enumerate()
            .map(|(r, wr)| {
                let g = gamma[r];
                Tensor::from_vec(wr.iter().map(|&w| w * g).collect(), n_sel, &dev)
            })
            .collect::<candle_core::Result<_>>()?;
        let sm = LayerScalarMix {
            per_type: true,
            weights,
            gamma,
            norms,
            norms_stacked,
            weights_gpu,
        };

        let q_query = Tensor::from_vec(make_vec(h, 0.5), (h, 1), &dev)?;
        let o_query = Tensor::from_vec(make_vec(h, 2.3), (h, 1), &dev)?;
        let qo_query = Tensor::cat(&[&q_query, &o_query], 1)?.contiguous()?;
        let pool = AttentiveSpanPool {
            q_query,
            o_query,
            qo_query,
            hidden_size: h,
            scale: 1.0 / (h as f64).sqrt(),
        };

        // 3 items with mixed q_types, variable window offsets, variable K, and an empty option span
        let item_lens = [10usize, 14, 7];
        let w_starts = [5usize, 20, 0];
        let q_types = [QTYPE_NOUL, QTYPE_CHOICE, QTYPE_SCORE];
        let q_spans = [(5, 8), (21, 26), (0, 3)];
        let o_spans_list = vec![
            vec![(8, 11), (11, 15)],
            vec![(26, 29), (29, 31), (31, 34), (34, 34)], // includes empty span
            vec![(3, 5), (5, 7), (2, 4)],
        ];

        let mut item_taps: Vec<(usize, Vec<Tensor>)> = Vec::new();
        let mut packed_per_layer: Vec<Vec<Tensor>> = vec![Vec::new(); n_sel];
        let mut item_windows: Vec<(usize, usize, usize)> = Vec::new();
        let mut offset = 0usize;

        for b in 0..3 {
            let mut taps_b = Vec::with_capacity(n_sel);
            for l in 0..n_sel {
                let t = Tensor::from_vec(
                    make_vec(item_lens[b] * h, (b * 10 + l) as f32),
                    (item_lens[b], h),
                    &dev,
                )?;
                packed_per_layer[l].push(t.clone());
                taps_b.push(t);
            }
            item_taps.push((w_starts[b], taps_b));
            item_windows.push((offset, w_starts[b], item_lens[b]));
            offset += item_lens[b];
        }

        let layer_taps: Vec<Tensor> = packed_per_layer
            .into_iter()
            .map(|parts| Tensor::cat(&parts, 0))
            .collect::<candle_core::Result<_>>()?;
        let packed = PackedTappedSpans {
            layer_taps,
            stacked_bf16_taps: None,
            item_windows,
            total_qo_tokens: offset,
        };

        // Packed vectorized path
        let mixed_packed = sm.mix_packed(&packed, &q_types)?;
        let (q_batched, o_batched, mask_batched, k_list) =
            pool.pool_packed_batch(&mixed_packed, &packed.item_windows, &q_spans, &o_spans_list)?;

        // Reference per-item path
        let max_k = 4usize;
        let mut q_ref_list = Vec::new();
        let mut o_ref_list = Vec::new();
        for b in 0..3 {
            let hid = sm.mix_item(&item_taps[b].1, q_types[b])?;
            let qv = pool.pool_spans(&hid, &[q_spans[b]], true, w_starts[b])?.squeeze(0)?;
            let ov = pool.pool_spans(&hid, &o_spans_list[b], false, w_starts[b])?;
            q_ref_list.push(qv);
            let k_i = o_spans_list[b].len();
            if k_i < max_k {
                let pad = Tensor::zeros((max_k - k_i, h), DType::F32, &dev)?;
                o_ref_list.push(Tensor::cat(&[ov, pad], 0)?);
            } else {
                o_ref_list.push(ov);
            }
        }
        let q_ref = Tensor::stack(&q_ref_list, 0)?;
        let o_ref = Tensor::stack(&o_ref_list, 0)?;

        assert_eq!(k_list, vec![2, 4, 3]);
        let q_diff: f32 = (&q_batched - &q_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        let o_diff: f32 = (&o_batched - &o_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        assert!(q_diff < 1e-5, "q_vecs max diff {q_diff} >= 1e-5");
        assert!(o_diff < 1e-5, "o_vecs max diff {o_diff} >= 1e-5");

        let mask_vals: Vec<Vec<f32>> = mask_batched.to_vec2()?;
        assert_eq!(mask_vals[0], vec![1.0, 1.0, 0.0, 0.0]);
        assert_eq!(mask_vals[1], vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(mask_vals[2], vec![1.0, 1.0, 1.0, 0.0]);
        Ok(())
    }

    #[test]
    fn skewed_option_span_pooling_matches_reference() -> Result<()> {
        let dev = Device::Cpu;
        let h = 16usize;
        let q_query = Tensor::from_vec(make_vec(h, 0.7), (h, 1), &dev)?;
        let o_query = Tensor::from_vec(make_vec(h, 1.9), (h, 1), &dev)?;
        let qo_query = Tensor::cat(&[&q_query, &o_query], 1)?.contiguous()?;
        let pool = AttentiveSpanPool {
            q_query,
            o_query,
            qo_query,
            hidden_size: h,
            scale: 1.0 / (h as f64).sqrt(),
        };

        // Case 1: 1 giant 200-token option + 3 tiny 3-token options, plus a second batch item
        // with 4-token options and a >4x skew case under VECTORIZED_SPAN_MAX_LEN (120 vs 3).
        let item_lens = [215usize, 136usize];
        let w_starts = [10usize, 0usize];
        let q_spans = [(10, 14), (0, 3)];
        let o_spans_list = vec![
            vec![(14, 17), (17, 217), (217, 220), (220, 223)],
            vec![(3, 6), (6, 126), (126, 129), (129, 132)],
        ];

        let mut item_mixed = Vec::new();
        let mut item_windows = Vec::new();
        let mut offset = 0usize;
        for b in 0..2 {
            let t = Tensor::from_vec(
                make_vec(item_lens[b] * h, (b * 17 + 3) as f32),
                (item_lens[b], h),
                &dev,
            )?;
            item_mixed.push(t);
            item_windows.push((offset, w_starts[b], item_lens[b]));
            offset += item_lens[b];
        }
        let mixed_packed = Tensor::cat(&item_mixed, 0)?;

        let (q_batched, o_batched, mask_batched, k_list) =
            pool.pool_packed_batch(&mixed_packed, &item_windows, &q_spans, &o_spans_list)?;
        assert_eq!(k_list, vec![4, 4]);

        let mut q_ref_list = Vec::new();
        let mut o_ref_list = Vec::new();
        for b in 0..2 {
            let qv = pool
                .pool_spans(&item_mixed[b], &[q_spans[b]], true, w_starts[b])?
                .squeeze(0)?;
            let ov = pool.pool_spans(&item_mixed[b], &o_spans_list[b], false, w_starts[b])?;
            q_ref_list.push(qv);
            o_ref_list.push(ov);
        }
        let q_ref = Tensor::stack(&q_ref_list, 0)?;
        let o_ref = Tensor::stack(&o_ref_list, 0)?;

        let q_diff: f32 = (&q_batched - &q_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        let o_diff: f32 = (&o_batched - &o_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        assert!(q_diff < 1e-5, "skewed q_vecs max diff {q_diff} >= 1e-5");
        assert!(o_diff < 1e-5, "skewed o_vecs max diff {o_diff} >= 1e-5");

        let mask_vals: Vec<Vec<f32>> = mask_batched.to_vec2()?;
        assert_eq!(mask_vals[0], vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(mask_vals[1], vec![1.0, 1.0, 1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn load_scalar_or_len1_accepts_both_empty_and_len1_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let mut tensors = std::collections::HashMap::new();
        tensors.insert("rg_scalar".to_string(), Tensor::new(0.25_f32, &dev)?);
        tensors.insert("rg_len1".to_string(), Tensor::new(&[0.25_f32][..], &dev)?);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        assert!((load_scalar_or_len1(&vb, "rg_scalar")? - 0.25).abs() < 1e-6);
        assert!((load_scalar_or_len1(&vb, "rg_len1")? - 0.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn per_type_scalar_mix_stacked_taps_mixed_q_types_matches_itemwise() -> Result<()> {
        let dev = Device::Cpu;
        let h = 8usize;
        let n_sel = 4usize;
        let jhc = JointHeadConfig {
            kind: "hybrid_sab".into(),
            hidden_size: h,
            num_layers: 24,
            width: 16,
            sab_heads: 2,
            sab_ffn: 32,
            scalar_mix_stride: 6,
            use_scalar_mix: true,
            per_type_scalar_mix: true,
            scalar_mix_layer_indices: None,
        };
        assert_eq!(jhc.selected_indices(), vec![5, 11, 17, 23]);

        let mut tensors = std::collections::HashMap::new();
        for i in 0..n_sel {
            let n_vals: Vec<f32> = (0..h).map(|d| 0.8 + 0.05 * (i + d) as f32).collect();
            tensors.insert(format!("norms.{i}.weight"), Tensor::from_vec(n_vals, h, &dev)?);
        }
        // Distinct weights and gammas per q_type (0=choice, 1=score, 2=noul)
        tensors.insert(
            "layer_logits".into(),
            Tensor::from_vec(
                vec![
                    2.0_f32, 0.0, -1.0, -2.0, // choice -> heavy layer 0
                    -2.0, -1.0, 0.0, 2.0, // score -> heavy layer 3
                    0.5, 0.5, 0.5, 0.5, // noul -> uniform
                ],
                (3, n_sel),
                &dev,
            )?,
        );
        tensors.insert("gamma".into(), Tensor::from_vec(vec![0.7_f32, 1.4, 1.0], 3, &dev)?);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let mix = LayerScalarMix::load(&jhc, n_sel, vb)?;

        // Packed stacked_bf16_taps layout with tail padding (total_qo_tokens=5, cap=8) & empty layer_taps
        let mut stacked_rows = Vec::new();
        let mut per_item_taps = vec![Vec::new(), Vec::new()];
        for l in 0..n_sel {
            let row: Vec<f32> = (0..8 * h)
                .map(|k| (((l * 31 + k) as f32) * 0.13).sin())
                .collect();
            let t = Tensor::from_vec(row, (8, h), &dev)?.to_dtype(DType::BF16)?;
            per_item_taps[0].push(t.narrow(0, 0, 2)?);
            per_item_taps[1].push(t.narrow(0, 2, 3)?);
            stacked_rows.push(t);
        }
        let stacked = Tensor::stack(&stacked_rows, 0)?;
        let packed = PackedTappedSpans {
            layer_taps: Vec::new(),
            stacked_bf16_taps: Some(stacked),
            item_windows: vec![(0, 0, 2), (2, 0, 3)],
            total_qo_tokens: 5,
        };

        let mixed = mix.mix_packed(&packed, &[0, 1])?;
        let ref0 = mix.mix_item(&per_item_taps[0], 0)?;
        let ref1 = mix.mix_item(&per_item_taps[1], 1)?;
        let ref_cat = Tensor::cat(&[&ref0, &ref1], 0)?;
        let diff: f32 = (&mixed - &ref_cat)?.abs()?.max_all()?.to_scalar()?;
        assert!(diff < 1e-5, "per-type stacked mix diff={diff}");
        Ok(())
    }
}
