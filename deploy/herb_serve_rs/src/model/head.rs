use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{linear, linear_no_bias, ops, Linear, Module, VarBuilder};

use crate::config::JointHeadConfig;
use crate::render::{softmax_f32, QTYPE_SCORE};

fn rms_norm_fp32(x: &Tensor, weight: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    ops::rms_norm(&xf, weight, eps)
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

        Ok(Self {
            per_type: cfg.per_type_scalar_mix,
            weights,
            gamma,
            norms,
        })
    }

    fn mix_item(&self, taps: &[Tensor], q_type_id: usize) -> Result<Tensor> {
        let row_idx = if self.per_type { q_type_id } else { 0 };
        let w = &self.weights[row_idx];
        let g = self.gamma[row_idx];
        let mut acc: Option<Tensor> = None;
        for (i, tap) in taps.iter().enumerate() {
            let normed = rms_norm_fp32(tap, &self.norms[i], 1e-6)?;
            let scaled = (normed * (w[i] as f64))?;
            acc = Some(match acc {
                None => scaled,
                Some(prev) => (prev + scaled)?,
            });
        }
        let sum = acc.context("LayerScalarMix received zero taps")?;
        Ok((sum * (g as f64))?)
    }
}

struct AttentiveSpanPool {
    q_query: Tensor, // [H, 1]
    o_query: Tensor, // [H, 1]
    hidden_size: usize,
    scale: f64,
}

impl AttentiveSpanPool {
    fn load(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let q_query = vb.get(hidden_size, "q_query")?.unsqueeze(1)?;
        let o_query = vb.get(hidden_size, "o_query")?.unsqueeze(1)?;
        Ok(Self {
            q_query,
            o_query,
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
        let rank_gate_t = vb.get((), "rank_gate")?;
        let rank_gate = rank_gate_t.to_scalar::<f32>()? as f64;

        let sab = SetAttentionBlock::load(cfg.width, cfg.sab_heads, cfg.sab_ffn, vb.pp("sab"))
            .context("loading sab")?;
        let lin_norm = vb.get(cfg.width, "lin_norm.weight")?;
        let lin_readout = linear_no_bias(cfg.width, 1, vb.pp("lin_readout"))?;

        let log_scale: Vec<f32> = vb.get(3, "log_scale")?.to_vec1()?;
        let card_slope: Vec<f32> = vb.get(3, "card_slope")?.to_vec1()?;
        let lin_gate: Vec<f32> = vb.get(3, "lin_gate")?.to_vec1()?;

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
            selected_indices,
            hidden_size: cfg.hidden_size,
            device: device.clone(),
        })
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
        let logits_2d: Vec<Vec<f32>> = out_batch.logits_2d.to_vec2()?;
        let mut out = Vec::with_capacity(out_batch.k_list.len());
        for (b, row) in logits_2d.into_iter().enumerate() {
            out.push(row[..out_batch.k_list[b]].to_vec());
        }
        Ok(out)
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
