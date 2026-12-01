//! Gated-LoRA `"type": "span"` engine + verbatim Unicode/UTF-16 decoder (`span_head.py` & `HERB_SPAN_API_CONTRACT.md`).
//!
//! Components:
//! 1. [`TaskLoRALinear`], [`SpanAdapterWeights`], and [`TaskLoRARegistry`]: load standalone flat
//!    `adapters/span_{mode}.safetensors` (`ner`, `pii`, `evidence`, `hallucination`, `router`, `custom`)
//!    with optional rank-32/rank-16 `lora_A`/`lora_B` weights + `SpanBilinearHead` weights.
//!    When `adapter_name` is `None`, [`TaskLoRALinear::forward`] executes the base `Linear` directly
//!    for exact `0.000000` diff on `noul`/`choice`/`score`/`box`.
//! 2. [`SpanBilinearHead`]: full-bidirectional boundary + biaffine pair existence `[B, L, L]`
//!    (strictly upper-triangular `0 <= i <= j < L`, `j - i + 1 <= max_span_tokens`),
//!    cosine label prototype scoring `[B, L, L, C]`, and temperature-calibrated
//!    `present_prob = sigmoid(present_logit / cal_span_T)`.
//! 3. [`decode_spans`] & [`candidates_from_head`]: pure-Rust decoder converting raw unescaped
//!    `target_text` UTF-8 byte offsets (from `tokenizers::Encoding::get_offsets()`) or char offsets
//!    into Unicode scalar `[start, end)` + optional `utf16_start`/`utf16_end` (when non-BMP chars
//!    are present), stripping leading `Ġ`/`▁` BPE markers & whitespace, with greedy NMS and
//!    `(start, -confidence)` deterministic sorting.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{embedding, ops, Embedding, Linear, Module, VarBuilder};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::model::nn_ops::{l2_normalize_last_dim, linear, linear_no_bias};

/// Canonical span modes supported by `/v1/systemone` `"type": "span"`.
pub const SPAN_MODES: &[&str] = &["ner", "pii", "evidence", "hallucination", "router", "custom"];

const NEG_MASK_VAL: f32 = -1e4;
const BPE_MARKERS: [char; 2] = ['\u{0120}', '\u{2581}']; // 'Ġ', '▁'

/// Offset coordinate unit for incoming [`SpanCandidate`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OffsetUnit {
    /// UTF-8 byte offsets into raw unescaped `target_text` (e.g. `tokenizers::Encoding::get_offsets()`).
    #[default]
    Byte,
    /// 0-based Unicode scalar code-point offsets into raw unescaped `target_text`.
    Char,
}

/// Configuration for [`SpanBilinearHead`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanHeadConfig {
    pub hidden_size: usize,
    pub proj_dim: usize,
    pub max_span_tokens: usize,
    pub cal_span_t: f64,
    pub label_scale: f64,
}

impl Default for SpanHeadConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            proj_dim: 192,
            max_span_tokens: 64,
            cal_span_t: 1.0,
            label_scale: 10.0,
        }
    }
}

/// One `(lora_A, lora_B)` pair for a single linear projection and task mode.
///
/// Pre-transposes `lora_a_t` (`[in_features, rank]`) and pre-scales `lora_b_scaled_t`
/// (`[rank, out_features]`) at load time so hot-path inference executes 2 contiguous GEMMs
/// with zero per-call `.t()` transposes and zero `delta * scaling` CUDA kernel launches.
#[derive(Debug, Clone)]
pub struct LoraPair {
    pub lora_a: Tensor, // [rank, in_features]
    pub lora_b: Tensor, // [out_features, rank]
    pub lora_a_t: Tensor, // [in_features, rank] contiguous
    pub lora_b_scaled_t: Tensor, // [rank, out_features] contiguous (pre-multiplied by scaling)
    pub scaling: f64,
}

impl LoraPair {
    pub fn new(lora_a: Tensor, lora_b: Tensor, alpha: f64) -> Result<Self> {
        let (rank_a, _in_f) = lora_a
            .dims2()
            .context("lora_A must be 2D [rank, in_features]")?;
        let (_out_f, rank_b) = lora_b
            .dims2()
            .context("lora_B must be 2D [out_features, rank]")?;
        if rank_a == 0 || rank_a != rank_b {
            bail!("Mismatched or zero LoRA rank: A={rank_a}, B={rank_b}");
        }
        let scaling = alpha / (rank_a as f64);
        let lora_a_t = lora_a.t()?.contiguous()?;
        let lora_b_scaled_t = if (scaling - 1.0).abs() < 1e-9 {
            lora_b.t()?.contiguous()?
        } else {
            (lora_b.clone() * scaling)?.t()?.contiguous()?
        };
        Ok(Self {
            lora_a,
            lora_b,
            lora_a_t,
            lora_b_scaled_t,
            scaling,
        })
    }

    pub fn rank(&self) -> usize {
        self.lora_a.dim(0).unwrap_or(0)
    }
}

/// Multi-adapter `Linear` wrapper matching `TaskLoRALinear` in `span_head.py`.
///
/// When `adapter_name` is `None`, delegates directly to `self.base.forward(x)` with zero extra
/// arithmetic, guaranteeing `0.000000` logit diff on `noul`/`choice`/`score`/`box`.
///
/// When `HERB_LORA_PREMERGE` is enabled (default `true`), `insert_adapter` pre-merges
/// `W_merged = (W_base_f32 + scaling * (lora_B_f32 @ lora_A_f32)).to_dtype(base_dtype)` into a
/// dedicated per-adapter `Linear` while keeping `self.base` completely untouched. That collapses
/// `168 × 3 = 504` extra CUDA kernel launches per forward pass down to **0**, bringing both
/// `adapter: "router"` and `type: "span"` inference down to base-backbone latency!
#[derive(Debug, Clone)]
pub struct TaskLoRALinear {
    pub base: Linear,
    pub adapters: HashMap<String, LoraPair>,
    pub merged_adapters: HashMap<String, Linear>,
}

fn lora_premerge_enabled() -> bool {
    std::env::var("HERB_LORA_PREMERGE")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(true)
}

impl TaskLoRALinear {
    pub fn new(base: Linear) -> Self {
        Self {
            base,
            adapters: HashMap::new(),
            merged_adapters: HashMap::new(),
        }
    }

    pub fn insert_adapter(&mut self, name: impl Into<String>, pair: LoraPair) {
        let name = name.into();
        if lora_premerge_enabled() {
            if let Ok(merged_lin) = self.build_merged_linear(&pair) {
                self.merged_adapters.insert(name.clone(), merged_lin);
            }
        }
        self.adapters.insert(name, pair);
    }

    fn build_merged_linear(&self, pair: &LoraPair) -> Result<Linear> {
        let base_w = self.base.weight();
        let base_dtype = base_w.dtype();
        let w_f32 = base_w.to_dtype(DType::F32)?;
        let a_f32 = pair.lora_a.to_dtype(DType::F32)?;
        let b_f32 = pair.lora_b.to_dtype(DType::F32)?;
        let delta = b_f32.matmul(&a_f32)?;
        let delta = if (pair.scaling - 1.0).abs() < 1e-9 {
            delta
        } else {
            (delta * pair.scaling)?
        };
        let merged_w = (w_f32 + delta)?.to_dtype(base_dtype)?.contiguous()?;
        Ok(Linear::new(merged_w, self.base.bias().cloned()))
    }

    pub fn forward(&self, x: &Tensor, adapter_name: Option<&str>) -> Result<Tensor> {
        let Some(name) = adapter_name else {
            return Ok(self.base.forward(x)?);
        };
        if let Some(merged) = self.merged_adapters.get(name) {
            return Ok(merged.forward(x)?);
        }
        let pair = self
            .adapters
            .get(name)
            .with_context(|| format!("Unknown task LoRA adapter '{name}'"))?;
        let base_out = self.base.forward(x)?;
        let dtype = x.dtype();
        let a_t = if pair.lora_a_t.dtype() != dtype {
            pair.lora_a_t.to_dtype(dtype)?
        } else {
            pair.lora_a_t.clone()
        };
        let b_t = if pair.lora_b_scaled_t.dtype() != dtype {
            pair.lora_b_scaled_t.to_dtype(dtype)?
        } else {
            pair.lora_b_scaled_t.clone()
        };
        let delta = if x.rank() == 2 {
            x.matmul(&a_t)?.matmul(&b_t)?
        } else {
            x.broadcast_matmul(&a_t)?.broadcast_matmul(&b_t)?
        };
        Ok((base_out + delta)?)
    }
}

/// Loaded weights for a single `adapters/span_{mode}.safetensors` bundle.
#[derive(Debug, Clone)]
pub struct SpanAdapterWeights {
    pub mode: String,
    pub lora_layers: BTreeMap<String, LoraPair>,
    pub head: Option<SpanBilinearHead>,
}

impl SpanAdapterWeights {
    /// Load a flat `span_{mode}.safetensors` file.
    ///
    /// Supports both `{module_path}.lora_A` / `.lora_B` keys (from `export_span_adapter_state_dict`)
    /// and `backbone.layers.{i}.*.span_{mode}_lora_{A,B}` keys, plus optional `span_head.*` tensors.
    pub fn load_safetensors(
        mode: impl Into<String>,
        path: &Path,
        head_cfg: &SpanHeadConfig,
        alpha: Option<f64>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mode = mode.into();
        let raw = candle_core::safetensors::load(path, device)
            .with_context(|| format!("loading span adapter safetensors {}", path.display()))?;
        Self::from_tensors(mode, raw, head_cfg, alpha, device, dtype)
    }

    /// Construct [`SpanAdapterWeights`] from an in-memory tensor map.
    pub fn from_tensors(
        mode: impl Into<String>,
        tensors: HashMap<String, Tensor>,
        head_cfg: &SpanHeadConfig,
        alpha: Option<f64>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mode = mode.into();
        let mut lora_a_map: HashMap<String, Tensor> = HashMap::new();
        let mut lora_b_map: HashMap<String, Tensor> = HashMap::new();
        let mut head_map: HashMap<String, Tensor> = HashMap::new();

        let inline_a_suffix = format!(".span_{mode}_lora_A");
        let inline_b_suffix = format!(".span_{mode}_lora_B");

        for (key, tensor) in tensors {
            if let Some(sub) = key.strip_prefix("span_head.") {
                head_map.insert(sub.to_string(), tensor);
            } else if let Some(mpath) = key.strip_suffix(".lora_A") {
                lora_a_map.insert(mpath.to_string(), tensor);
            } else if let Some(mpath) = key.strip_suffix(".lora_B") {
                lora_b_map.insert(mpath.to_string(), tensor);
            } else if let Some(mpath) = key.strip_suffix(&inline_a_suffix) {
                lora_a_map.insert(mpath.to_string(), tensor);
            } else if let Some(mpath) = key.strip_suffix(&inline_b_suffix) {
                lora_b_map.insert(mpath.to_string(), tensor);
            } else {
                bail!("Unexpected key '{key}' in span adapter '{mode}'");
            }
        }

        let mut lora_layers = BTreeMap::new();
        for (mpath, a) in lora_a_map {
            let b = lora_b_map
                .remove(&mpath)
                .with_context(|| format!("Missing lora_B for module '{mpath}'"))?;
            let rank = a.dim(0).context("lora_A must be 2D")?;
            let eff_alpha = alpha.unwrap_or(rank as f64);
            let pair = LoraPair::new(a.to_dtype(dtype)?, b.to_dtype(dtype)?, eff_alpha)?;
            lora_layers.insert(mpath, pair);
        }
        if let Some(dangling) = lora_b_map.keys().next() {
            bail!("Missing lora_A for module '{dangling}'");
        }

        let head = if head_map.is_empty() {
            None
        } else {
            let inferred_hidden = head_map
                .get("start_proj.weight")
                .and_then(|t| t.dim(1).ok())
                .unwrap_or(head_cfg.hidden_size);
            let inferred_proj = head_map
                .get("biaffine")
                .and_then(|t| t.dim(0).ok())
                .unwrap_or(head_cfg.proj_dim);
            let inferred_max_span = head_map
                .get("width_emb.weight")
                .and_then(|t| t.dim(0).ok())
                .unwrap_or(head_cfg.max_span_tokens);
            let eff_cfg = SpanHeadConfig {
                hidden_size: inferred_hidden,
                proj_dim: inferred_proj,
                max_span_tokens: inferred_max_span,
                cal_span_t: head_cfg.cal_span_t,
                label_scale: head_cfg.label_scale,
            };
            let vb = VarBuilder::from_tensors(head_map, dtype, device);
            Some(SpanBilinearHead::load(&eff_cfg, vb)?)
        };

        Ok(Self {
            mode,
            lora_layers,
            head,
        })
    }
}

/// Registry holding per-mode [`SpanAdapterWeights`] keyed by mode (`ner`, `pii`, `evidence`, ...).
#[derive(Debug, Default, Clone)]
pub struct TaskLoRARegistry {
    adapters: HashMap<String, SpanAdapterWeights>,
}

impl TaskLoRARegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, weights: SpanAdapterWeights) {
        self.adapters.insert(weights.mode.clone(), weights);
    }

    pub fn get(&self, mode: &str) -> Option<&SpanAdapterWeights> {
        self.adapters.get(mode)
    }

    pub fn head_for(&self, mode: &str) -> Option<&SpanBilinearHead> {
        self.adapters.get(mode).and_then(|w| w.head.as_ref())
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn modes(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = self.adapters.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }
}

/// Outputs of [`SpanBilinearHead::forward`].
#[derive(Debug, Clone)]
pub struct SpanHeadOutput {
    /// `[B, L]` boundary start logits (`NEG_MASK_VAL` at masked positions).
    pub start_logits: Tensor,
    /// `[B, L]` boundary end logits (`NEG_MASK_VAL` at masked positions).
    pub end_logits: Tensor,
    /// `[B, L, L]` span existence logits (`NEG_MASK_VAL` outside `0 <= i <= j`, `width <= max_span_tokens`, or masked tokens).
    pub pair_logits: Tensor,
    /// `[B, L, L]` U8 mask (`1` = valid candidate pair, `0` = masked).
    pub valid_mask: Tensor,
    /// Optional `[B, L, L, C]` cosine label logits.
    pub label_logits: Option<Tensor>,
    /// Optional `[B, L, L, C]` softmax label probabilities.
    pub label_probs: Option<Tensor>,
    /// `[B]` sequence-level presence logits.
    pub present_logit: Tensor,
    /// `[B]` calibrated presence probabilities `sigmoid(present_logit / cal_span_T)` in `f64`.
    pub present_prob: Vec<f64>,
}

/// Biaffine span head over full-bidirectional last-layer hidden states (`SpanBilinearHead` in `span_head.py`).
#[derive(Debug, Clone)]
pub struct SpanBilinearHead {
    pub start_proj: Linear,
    pub end_proj: Linear,
    pub start_out: Linear,
    pub end_out: Linear,
    pub biaffine: Tensor, // [proj_dim, proj_dim]
    pub width_emb: Embedding,
    pub span_proj: Linear,  // no bias
    pub label_proj: Linear, // no bias
    pub present: Linear,    // [hidden_size + 1, 1]
    pub proj_dim: usize,
    pub max_span_tokens: usize,
    pub label_scale: f64,
    pub cal_span_t: f64,
    pub dtype: DType,
}

impl SpanBilinearHead {
    pub fn load(cfg: &SpanHeadConfig, vb: VarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        let start_proj = linear(cfg.hidden_size, cfg.proj_dim, vb.pp("start_proj"))?;
        let end_proj = linear(cfg.hidden_size, cfg.proj_dim, vb.pp("end_proj"))?;
        let start_out = linear(cfg.proj_dim, 1, vb.pp("start_out"))?;
        let end_out = linear(cfg.proj_dim, 1, vb.pp("end_out"))?;
        let biaffine = vb.get((cfg.proj_dim, cfg.proj_dim), "biaffine")?;
        let width_emb = embedding(cfg.max_span_tokens, 1, vb.pp("width_emb"))?;
        let span_proj = linear_no_bias(cfg.proj_dim, cfg.proj_dim, vb.pp("span_proj"))?;
        let label_proj = linear_no_bias(cfg.hidden_size, cfg.proj_dim, vb.pp("label_proj"))?;
        let present = linear(cfg.hidden_size + 1, 1, vb.pp("present"))?;

        let cal_span_t = if vb.contains_tensor("cal_span_T") {
            let t = vb
                .get((), "cal_span_T")
                .or_else(|_| vb.get((1,), "cal_span_T"))?;
            let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            vals.first().copied().unwrap_or(cfg.cal_span_t as f32) as f64
        } else {
            cfg.cal_span_t
        };

        Ok(Self {
            start_proj,
            end_proj,
            start_out,
            end_out,
            biaffine,
            width_emb,
            span_proj,
            label_proj,
            present,
            proj_dim: cfg.proj_dim,
            max_span_tokens: cfg.max_span_tokens,
            label_scale: cfg.label_scale,
            cal_span_t: cal_span_t.max(1e-6),
            dtype,
        })
    }

    /// Build `[L, L]` U8 upper-triangular width mask (`1` where `0 <= i <= j` and `j - i + 1 <= max_span_tokens`).
    pub fn pair_mask(&self, len: usize, device: &Device) -> Result<Tensor> {
        let mut mask = vec![0u8; len * len];
        for i in 0..len {
            let max_j = (i + self.max_span_tokens).min(len);
            for j in i..max_j {
                mask[i * len + j] = 1;
            }
        }
        Ok(Tensor::from_vec(mask, (len, len), device)?)
    }

    /// Run forward pass on `h_target: [B, L_t, D]`, optional `attention_mask: [B, L_t]`, and optional `e_labels: [B, C, D]`.
    pub fn forward(
        &self,
        h_target: &Tensor,
        attention_mask: Option<&Tensor>,
        e_labels: Option<&Tensor>,
    ) -> Result<SpanHeadOutput> {
        let (b, l, _d) = h_target.dims3()?;
        let dev = h_target.device();
        let h = if h_target.dtype() != self.dtype {
            h_target.to_dtype(self.dtype)?
        } else {
            h_target.clone()
        };

        let tok_u8 = match attention_mask {
            Some(m) => {
                let zero = Tensor::zeros((b, l), DType::F32, dev)?;
                m.to_dtype(DType::F32)?.ne(&zero)?
            }
            None => Tensor::ones((b, l), DType::U8, dev)?,
        };
        let tok_f = tok_u8.to_dtype(self.dtype)?;

        let s = self.start_proj.forward(&h)?.gelu_erf()?; // [B, L, P]
        let e = self.end_proj.forward(&h)?.gelu_erf()?; // [B, L, P]

        let neg_bl = Tensor::full(NEG_MASK_VAL, (b, l), dev)?.to_dtype(self.dtype)?;
        let start_raw = self.start_out.forward(&s)?.squeeze(D::Minus1)?;
        let end_raw = self.end_out.forward(&e)?.squeeze(D::Minus1)?;
        let start_logits = tok_u8.where_cond(&start_raw, &neg_bl)?;
        let end_logits = tok_u8.where_cond(&end_raw, &neg_bl)?;

        // Biaffine pair score: einsum("bid,de,bje->bij", s, biaffine, e) / sqrt(proj_dim)
        let s_bi = s
            .reshape((b * l, self.proj_dim))?
            .matmul(&self.biaffine)?
            .reshape((b, l, self.proj_dim))?;
        let e_t = e.transpose(1, 2)?.contiguous()?;
        let mut pair = (s_bi.matmul(&e_t)? / (self.proj_dim as f64).sqrt())?;

        // Width embedding [L, L] -> [1, L, L]
        let mut widx_vec = Vec::with_capacity(l * l);
        let max_w_idx = self.max_span_tokens.saturating_sub(1);
        for i in 0..l {
            for j in 0..l {
                let w = if j >= i { (j - i).min(max_w_idx) } else { 0 };
                widx_vec.push(w as u32);
            }
        }
        let widx = Tensor::from_vec(widx_vec, (l, l), dev)?;
        let w_emb = self
            .width_emb
            .forward(&widx)?
            .squeeze(D::Minus1)?
            .unsqueeze(0)?;
        pair = pair.broadcast_add(&w_emb)?;

        // valid = pair_mask(l)[None] & tok[:, :, None] & tok[:, None, :]
        let base_mask = self.pair_mask(l, dev)?.unsqueeze(0)?; // [1, L, L]
        let tok_row = tok_u8.unsqueeze(2)?; // [B, L, 1]
        let tok_col = tok_u8.unsqueeze(1)?; // [B, 1, L]
        let tok_pair = tok_row.broadcast_mul(&tok_col)?; // [B, L, L]
        let valid_mask = base_mask.broadcast_mul(&tok_pair)?; // [B, L, L] U8

        let neg_bll = Tensor::full(NEG_MASK_VAL, (b, l, l), dev)?.to_dtype(self.dtype)?;
        let pair_logits = valid_mask.where_cond(&pair, &neg_bll)?;

        // Optional open-vocabulary label cosine similarity
        let (label_logits, label_probs) = if let Some(el) = e_labels {
            let el_cast = if el.dtype() != self.dtype {
                el.to_dtype(self.dtype)?
            } else {
                el.clone()
            };
            let (_eb, c, _ed) = el_cast.dims3()?;
            // span_proj has bias=False, so span_proj(s_i + e_j) == span_proj(s_i) + span_proj(e_j)
            let sp_s = self.span_proj.forward(&s)?.unsqueeze(2)?; // [B, L, 1, P]
            let sp_e = self.span_proj.forward(&e)?.unsqueeze(1)?; // [B, 1, L, P]
            let span_vec = l2_normalize_last_dim(&sp_s.broadcast_add(&sp_e)?, 1e-12)?;
            let proto = l2_normalize_last_dim(&self.label_proj.forward(&el_cast)?, 1e-12)?; // [B, C, P]
            let proto_t = proto.transpose(1, 2)?.contiguous()?; // [B, P, C]
            let ll = (span_vec
                .reshape((b, l * l, self.proj_dim))?
                .matmul(&proto_t)?
                .reshape((b, l, l, c))?
                * self.label_scale)?;
            let lp = if c > 1 {
                ops::softmax_last_dim(&ll.to_dtype(DType::F32)?)?
            } else {
                Tensor::ones((b, l, l, 1), DType::F32, dev)?
            };
            (Some(ll), Some(lp))
        } else {
            (None, None)
        };

        // Sequence-level presence logit & temperature-calibrated present_prob
        let tok_col_f = tok_f.unsqueeze(2)?; // [B, L, 1]
        let denom = tok_col_f.sum(1)?.clamp(1.0, f64::INFINITY)?; // [B, 1]
        let mean = h.broadcast_mul(&tok_col_f)?.sum(1)?.broadcast_div(&denom)?; // [B, D]
        let top = pair_logits
            .reshape((b, l * l))?
            .max_keepdim(D::Minus1)?
            .clamp(NEG_MASK_VAL as f64, f64::INFINITY)?; // [B, 1]
        let cat = Tensor::cat(&[&mean, &top], D::Minus1)?; // [B, D + 1]
        let present_logit = self.present.forward(&cat)?.squeeze(D::Minus1)?; // [B]

        let logit_vec = present_logit.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let present_prob = logit_vec
            .into_iter()
            .map(|v| sigmoid_f64((v as f64) / self.cal_span_t))
            .collect();

        Ok(SpanHeadOutput {
            start_logits,
            end_logits,
            pair_logits,
            valid_mask,
            label_logits,
            label_probs,
            present_logit,
            present_prob,
        })
    }

    /// Fast single-item inference path that avoids unused `start_out`/`end_out` projections and
    /// computes `span_proj` + cosine label similarity ONLY on the `M` candidate `(i, j)` pairs
    /// passing `sigmoid(pair_logit) >= min_confidence` (instead of all `L×L` pairs).
    ///
    /// Mathematically equivalent to [`Self::forward`] + [`candidates_from_head`] while avoiding
    /// the `[1, L, L, P]` intermediate tensor and `[L, L, C]` GPU-to-CPU copy (and skipping
    /// label scoring entirely when `M == 0` or `C <= 1`).
    pub fn forward_single_candidates(
        &self,
        h_target: &Tensor,
        token_offsets: &[(usize, usize)],
        e_labels: Option<&Tensor>,
        label_names: &[String],
        min_confidence: f64,
        mode: &str,
    ) -> Result<(f64, Vec<SpanCandidate>)> {
        let (b, l, d) = h_target.dims3()?;
        if b != 1 {
            bail!("forward_single_candidates requires B=1, got B={b}");
        }
        let dev = h_target.device();
        let h = if h_target.dtype() != self.dtype {
            h_target.to_dtype(self.dtype)?
        } else {
            h_target.clone()
        };

        let n = token_offsets.len().min(l);
        let mut tok_valid = vec![0u8; l];
        for i in 0..n {
            if token_offsets[i].1 > token_offsets[i].0 {
                tok_valid[i] = 1;
            }
        }
        let tok_u8 = Tensor::from_vec(tok_valid.clone(), (1, l), dev)?;
        let tok_f = tok_u8.to_dtype(self.dtype)?;

        let s = self.start_proj.forward(&h)?.gelu_erf()?; // [1, L, P]
        let e = self.end_proj.forward(&h)?.gelu_erf()?; // [1, L, P]

        // Biaffine pair score: (s @ biaffine) @ e^T / sqrt(proj_dim)
        let s_2d = s.reshape((l, self.proj_dim))?;
        let e_2d = e.reshape((l, self.proj_dim))?;
        let s_bi = s_2d.matmul(&self.biaffine)?; // [L, P]
        let e_t = e_2d.t()?.contiguous()?; // [P, L]
        let mut pair = (s_bi.matmul(&e_t)? / (self.proj_dim as f64).sqrt())?; // [L, L]

        // Build width indices and valid pair mask in one tight pass
        let max_w_idx = self.max_span_tokens.saturating_sub(1);
        let mut widx_vec = vec![0u32; l * l];
        let mut valid_vec = vec![0u8; l * l];
        for i in 0..l {
            let max_j = (i + self.max_span_tokens).min(l);
            let ti = tok_valid[i] == 1;
            for j in i..max_j {
                let idx = i * l + j;
                widx_vec[idx] = (j - i).min(max_w_idx) as u32;
                if ti && tok_valid[j] == 1 {
                    valid_vec[idx] = 1;
                }
            }
        }
        let widx = Tensor::from_vec(widx_vec, (l, l), dev)?;
        let w_emb = self.width_emb.forward(&widx)?.squeeze(D::Minus1)?; // [L, L]
        pair = (pair + w_emb)?;

        let valid_t = Tensor::from_vec(valid_vec, (l, l), dev)?;
        let neg_ll = Tensor::full(NEG_MASK_VAL, (l, l), dev)?.to_dtype(self.dtype)?;
        let pair_logits = valid_t.where_cond(&pair, &neg_ll)?; // [L, L]

        // Sequence-level presence logit & temperature-calibrated present_prob
        let h_2d = h.reshape((l, d))?;
        let tok_col_f = tok_f.reshape((l, 1))?;
        let denom = tok_col_f.sum(0)?.clamp(1.0, f64::INFINITY)?; // [1]
        let mean = h_2d
            .broadcast_mul(&tok_col_f)?
            .sum(0)?
            .broadcast_div(&denom)?
            .unsqueeze(0)?; // [1, D]
        let top = pair_logits
            .flatten_all()?
            .max_keepdim(0)?
            .clamp(NEG_MASK_VAL as f64, f64::INFINITY)?
            .unsqueeze(0)?; // [1, 1]
        let cat = Tensor::cat(&[&mean, &top], D::Minus1)?; // [1, D + 1]
        let present_logit = self
            .present
            .forward(&cat)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let present_prob = sigmoid_f64((present_logit[0] as f64) / self.cal_span_t);

        // Fetch pair_logits [L, L] once and filter active candidates on CPU
        let pair_vals = pair_logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut active: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n {
            if tok_valid[i] == 0 {
                continue;
            }
            let max_j = (i + self.max_span_tokens).min(n);
            for j in i..max_j {
                if tok_valid[j] == 0 {
                    continue;
                }
                let ex = sigmoid_f64(pair_vals[i * l + j] as f64);
                if ex >= min_confidence {
                    active.push((i, j, ex));
                }
            }
        }
        if active.is_empty() {
            return Ok((present_prob, Vec::new()));
        }

        // Sparse candidate-only label scoring: [M, P] instead of [1, L, L, P]!
        let m = active.len();
        let multi_label_probs: Option<(Vec<f32>, usize)> = if let Some(el) = e_labels {
            let (_eb, c, _ed) = el.dims3()?;
            if c > 1 && c == label_names.len() {
                let el_2d = if el.dtype() != self.dtype {
                    el.to_dtype(self.dtype)?.reshape((c, d))?
                } else {
                    el.reshape((c, d))?
                };
                let i_idx = Tensor::from_vec(
                    active.iter().map(|&(i, _, _)| i as u32).collect::<Vec<_>>(),
                    (m,),
                    dev,
                )?;
                let j_idx = Tensor::from_vec(
                    active.iter().map(|&(_, j, _)| j as u32).collect::<Vec<_>>(),
                    (m,),
                    dev,
                )?;
                // span_proj has bias=None, so span_proj(s_i + e_j) == span_proj(s_i) + span_proj(e_j)
                let sum_se = (s_2d.index_select(&i_idx, 0)? + e_2d.index_select(&j_idx, 0)?)?;
                let span_vec =
                    l2_normalize_last_dim(&self.span_proj.forward(&sum_se)?, 1e-12)?; // [M, P]
                let proto = l2_normalize_last_dim(&self.label_proj.forward(&el_2d)?, 1e-12)?; // [C, P]
                let proto_t = proto.t()?.contiguous()?; // [P, C]
                let ll = (span_vec.matmul(&proto_t)? * self.label_scale)?; // [M, C]
                let lp = ops::softmax_last_dim(&ll.to_dtype(DType::F32)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                Some((lp, c))
            } else {
                None
            }
        } else {
            None
        };

        let mut cands = Vec::with_capacity(m);
        for (k, &(i, j, ex)) in active.iter().enumerate() {
            let a = token_offsets[i].0;
            let b_end = token_offsets[j].1;
            let (label, confidence, label_probabilities) =
                if let Some((ref lp_vec, c)) = multi_label_probs {
                    let base = k * c;
                    let mut probs = IndexMap::with_capacity(c);
                    let mut best_name = label_names[0].clone();
                    let mut best_p = -1.0_f64;
                    for (idx, name) in label_names.iter().enumerate() {
                        let p = lp_vec[base + idx] as f64;
                        if p > best_p {
                            best_p = p;
                            best_name = name.clone();
                        }
                        probs.insert(name.clone(), p);
                    }
                    (Some(best_name), ex * best_p, Some(probs))
                } else if !label_names.is_empty() {
                    let mut probs = IndexMap::with_capacity(1);
                    probs.insert(label_names[0].clone(), 1.0);
                    (Some(label_names[0].clone()), ex, Some(probs))
                } else {
                    (Some(mode.to_string()), ex, None)
                };
            cands.push(SpanCandidate {
                start: a,
                end: b_end,
                label,
                confidence,
                label_probabilities,
            });
        }
        Ok((present_prob, cands))
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Raw candidate span emitted by [`candidates_from_head`] or constructed directly for [`decode_spans`].
#[derive(Debug, Clone)]
pub struct SpanCandidate {
    pub start: usize,
    pub end: usize,
    pub label: Option<String>,
    pub confidence: f64,
    pub label_probabilities: Option<IndexMap<String, f64>>,
}

/// Extract candidate spans from [`SpanHeadOutput`] for `batch_index`, using `token_offsets`
/// from `tokenizers::Encoding::get_offsets()` (special tokens `(0, 0)` are skipped).
pub fn candidates_from_head(
    out: &SpanHeadOutput,
    token_offsets: &[(usize, usize)],
    label_names: &[String],
    batch_index: usize,
    min_confidence: f64,
    mode: &str,
) -> Result<Vec<SpanCandidate>> {
    let pair_slice = out.pair_logits.get(batch_index)?.to_dtype(DType::F32)?;
    let (l, l2) = pair_slice.dims2()?;
    debug_assert_eq!(l, l2);
    let pair_probs = ops::sigmoid(&pair_slice)?.flatten_all()?.to_vec1::<f32>()?;

    let lp_data: Option<(Vec<f32>, usize)> = match &out.label_probs {
        Some(lp) => {
            let lp_b = lp.get(batch_index)?.to_dtype(DType::F32)?;
            let (_l1, _l2, c) = lp_b.dims3()?;
            Some((lp_b.flatten_all()?.to_vec1::<f32>()?, c))
        }
        None => None,
    };

    let n = token_offsets.len().min(l);
    let mut cands = Vec::new();
    for i in 0..n {
        if token_offsets[i] == (0, 0) {
            continue;
        }
        for j in i..n {
            if token_offsets[j] == (0, 0) {
                continue;
            }
            let ex = pair_probs[i * l + j] as f64;
            if ex < min_confidence {
                continue;
            }
            let a = token_offsets[i].0;
            let b = token_offsets[j].1;

            let (label, confidence, label_probabilities) =
                if let Some((ref lp_vec, c)) = lp_data {
                    if !label_names.is_empty() && c == label_names.len() {
                        let base = (i * l + j) * c;
                        let mut probs = IndexMap::with_capacity(c);
                        let mut best_name = label_names[0].clone();
                        let mut best_p = -1.0_f64;
                        for (idx, name) in label_names.iter().enumerate() {
                            let p = lp_vec[base + idx] as f64;
                            if p > best_p {
                                best_p = p;
                                best_name = name.clone();
                            }
                            probs.insert(name.clone(), p);
                        }
                        (Some(best_name), ex * best_p, Some(probs))
                    } else {
                        (
                            label_names.first().cloned().or_else(|| Some(mode.to_string())),
                            ex,
                            None,
                        )
                    }
                } else if !label_names.is_empty() {
                    let mut probs = IndexMap::with_capacity(1);
                    probs.insert(label_names[0].clone(), 1.0);
                    (Some(label_names[0].clone()), ex, Some(probs))
                } else {
                    (Some(mode.to_string()), ex, None)
                };

            cands.push(SpanCandidate {
                start: a,
                end: b,
                label,
                confidence,
                label_probabilities,
            });
        }
    }
    Ok(cands)
}

/// Options controlling [`decode_spans`].
#[derive(Debug, Clone)]
pub struct DecodeOptions {
    pub mode: String,
    pub target: String,
    pub threshold: f64,
    pub max_spans: usize,
    pub allow_overlap: bool,
    pub present_prob: f64,
    pub offset_unit: OffsetUnit,
    pub ndigits: Option<u32>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            mode: "custom".to_string(),
            target: String::new(),
            threshold: 0.5,
            max_spans: 32,
            allow_overlap: false,
            present_prob: 0.0,
            offset_unit: OffsetUnit::Byte,
            ndigits: Some(4),
        }
    }
}

/// Single decoded span in `answers.<qid>.spans` (`HERB_SPAN_API_CONTRACT.md` §3).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpanItem {
    pub text: String,
    pub start: usize,
    pub end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utf16_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utf16_end: Option<usize>,
    pub label: String,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_probabilities: Option<IndexMap<String, f64>>,
}

/// Full `answers.<qid>` payload for `"type": "span"` (`HERB_SPAN_API_CONTRACT.md` §3).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpanAnswer {
    #[serde(rename = "type")]
    pub kind: String,
    pub mode: String,
    pub target: String,
    pub target_char_len: usize,
    pub present_prob: f64,
    pub spans: Vec<SpanItem>,
}

#[inline]
fn round_opt(v: f64, ndigits: Option<u32>) -> f64 {
    match ndigits {
        Some(d) => {
            let factor = 10_f64.powi(d as i32);
            (v * factor).round() / factor
        }
        None => v,
    }
}

/// Snap a byte index down to the nearest valid UTF-8 char boundary in `s`.
#[inline]
fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Snap a byte index up to the nearest valid UTF-8 char boundary in `s`.
#[inline]
fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    let len = s.len();
    if idx >= len {
        return len;
    }
    while idx < len && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Map a 0-based Unicode scalar offset to a UTF-8 byte index in `s`.
fn char_to_byte_map(s: &str) -> Vec<usize> {
    let mut map: Vec<usize> = s.char_indices().map(|(bi, _)| bi).collect();
    map.push(s.len());
    map
}

#[derive(Debug, Clone)]
struct NormSpan {
    byte_start: usize,
    byte_end: usize,
    start: usize,
    end: usize,
    label: String,
    confidence: f64,
    probs: Option<IndexMap<String, f64>>,
}

/// Decode candidate spans against **raw unescaped `target_text`** into [`SpanAnswer`].
///
/// Guarantees:
/// - `0 <= span.start < span.end <= target_char_len` (Unicode scalar code points).
/// - `span.text == target_text[utf8_start..utf8_end]` verbatim after stripping leading `Ġ`/`▁`
///   and leading/trailing whitespace.
/// - `utf16_start`/`utf16_end` are emitted ONLY when non-BMP characters shift UTF-16 offsets
///   relative to Unicode scalar offsets.
/// - Greedy confidence NMS (`allow_overlap=false` across all labels; `true` per-label),
///   `max_spans` truncation, and deterministic `(start, -confidence)` sort.
pub fn decode_spans(
    target_text: &str,
    candidates: &[SpanCandidate],
    opts: &DecodeOptions,
) -> SpanAnswer {
    let char_len = target_text.chars().count();
    let char_map = if opts.offset_unit == OffsetUnit::Char {
        Some(char_to_byte_map(target_text))
    } else {
        None
    };

    let mut norm: Vec<NormSpan> = Vec::new();
    for c in candidates {
        if c.confidence < opts.threshold {
            continue;
        }
        let (mut ba, mut bb) = if let Some(ref cmap) = char_map {
            let ca = c.start.min(char_len);
            let cb = c.end.min(char_len);
            (cmap[ca], cmap[cb])
        } else {
            (
                floor_char_boundary(target_text, c.start),
                ceil_char_boundary(target_text, c.end),
            )
        };
        if ba >= bb {
            continue;
        }

        // Strip leading BPE markers ('Ġ', '▁') and whitespace.
        while ba < bb {
            if let Some(ch) = target_text[ba..bb].chars().next() {
                if BPE_MARKERS.contains(&ch) || ch.is_whitespace() {
                    ba += ch.len_utf8();
                    continue;
                }
            }
            break;
        }
        // Strip trailing whitespace.
        while bb > ba {
            if let Some(ch) = target_text[ba..bb].chars().next_back() {
                if ch.is_whitespace() {
                    bb -= ch.len_utf8();
                    continue;
                }
            }
            break;
        }
        if ba >= bb {
            continue;
        }

        let start = target_text[..ba].chars().count();
        let end = start + target_text[ba..bb].chars().count();
        if start >= end || end > char_len {
            continue;
        }

        let label = match &c.label {
            Some(l) if !l.is_empty() => l.clone(),
            _ => opts.mode.clone(),
        };

        norm.push(NormSpan {
            byte_start: ba,
            byte_end: bb,
            start,
            end,
            label,
            confidence: c.confidence,
            probs: c.label_probabilities.clone(),
        });
    }

    // Sort by (-confidence, start, end) for greedy NMS.
    norm.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut kept: Vec<NormSpan> = Vec::with_capacity(opts.max_spans.min(norm.len()));
    for s in norm {
        if kept.len() >= opts.max_spans {
            break;
        }
        let clash = kept.iter().any(|k| {
            s.start < k.end && k.start < s.end && (!opts.allow_overlap || k.label == s.label)
        });
        if !clash {
            kept.push(s);
        }
    }

    // Final deterministic order: (start ascending, confidence descending).
    kept.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });

    let spans = kept
        .into_iter()
        .map(|s| {
            let text = target_text[s.byte_start..s.byte_end].to_string();
            let u0 = target_text[..s.byte_start].encode_utf16().count();
            let u1 = u0 + text.encode_utf16().count();
            let (utf16_start, utf16_end) = if u0 != s.start || u1 != s.end {
                (Some(u0), Some(u1))
            } else {
                (None, None)
            };
            let label_probabilities = s.probs.map(|pm| {
                pm.into_iter()
                    .map(|(k, v)| (k, round_opt(v, opts.ndigits)))
                    .collect()
            });
            SpanItem {
                text,
                start: s.start,
                end: s.end,
                utf16_start,
                utf16_end,
                label: s.label,
                confidence: round_opt(s.confidence, opts.ndigits),
                label_probabilities,
            }
        })
        .collect();

    SpanAnswer {
        kind: "span".to_string(),
        mode: opts.mode.clone(),
        target: opts.target.clone(),
        target_char_len: char_len,
        present_prob: round_opt(opts.present_prob, opts.ndigits),
        spans,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_head(hidden_size: usize, proj_dim: usize, max_span_tokens: usize, cal_span_t: f64) -> Result<SpanBilinearHead> {
        let dev = Device::Cpu;
        let mut map = HashMap::new();
        map.insert(
            "start_proj.weight".to_string(),
            (Tensor::ones((proj_dim, hidden_size), DType::F32, &dev)? * 0.01)?,
        );
        map.insert(
            "start_proj.bias".to_string(),
            Tensor::zeros(proj_dim, DType::F32, &dev)?,
        );
        map.insert(
            "end_proj.weight".to_string(),
            (Tensor::ones((proj_dim, hidden_size), DType::F32, &dev)? * 0.01)?,
        );
        map.insert(
            "end_proj.bias".to_string(),
            Tensor::zeros(proj_dim, DType::F32, &dev)?,
        );
        map.insert(
            "start_out.weight".to_string(),
            (Tensor::ones((1, proj_dim), DType::F32, &dev)? * 0.05)?,
        );
        map.insert("start_out.bias".to_string(), Tensor::zeros(1, DType::F32, &dev)?);
        map.insert(
            "end_out.weight".to_string(),
            (Tensor::ones((1, proj_dim), DType::F32, &dev)? * 0.05)?,
        );
        map.insert("end_out.bias".to_string(), Tensor::zeros(1, DType::F32, &dev)?);
        map.insert(
            "biaffine".to_string(),
            Tensor::eye(proj_dim, DType::F32, &dev)?,
        );
        map.insert(
            "width_emb.weight".to_string(),
            Tensor::zeros((max_span_tokens, 1), DType::F32, &dev)?,
        );
        map.insert(
            "span_proj.weight".to_string(),
            Tensor::eye(proj_dim, DType::F32, &dev)?,
        );
        map.insert(
            "label_proj.weight".to_string(),
            (Tensor::ones((proj_dim, hidden_size), DType::F32, &dev)? * 0.02)?,
        );
        map.insert(
            "present.weight".to_string(),
            (Tensor::ones((1, hidden_size + 1), DType::F32, &dev)? * 0.1)?,
        );
        map.insert("present.bias".to_string(), Tensor::zeros(1, DType::F32, &dev)?);
        map.insert(
            "cal_span_T".to_string(),
            Tensor::new(cal_span_t as f32, &dev)?,
        );

        let cfg = SpanHeadConfig {
            hidden_size,
            proj_dim,
            max_span_tokens,
            cal_span_t,
            label_scale: 10.0,
        };
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        SpanBilinearHead::load(&cfg, vb)
    }

    #[test]
    fn span_bilinear_head_shapes_mask_and_calibration() -> Result<()> {
        let dev = Device::Cpu;
        let (b, l, d, c, p, max_w) = (2, 5, 16, 3, 8, 3);
        let head = zero_head(d, p, max_w, 2.0)?;
        let h = Tensor::ones((b, l, d), DType::F32, &dev)?;
        let mask = Tensor::from_vec(
            vec![1u8, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            (b, l),
            &dev,
        )?;
        let e_labels = Tensor::ones((b, c, d), DType::F32, &dev)?;
        let out = head.forward(&h, Some(&mask), Some(&e_labels))?;

        assert_eq!(out.start_logits.dims2()?, (b, l));
        assert_eq!(out.end_logits.dims2()?, (b, l));
        assert_eq!(out.pair_logits.dims3()?, (b, l, l));
        assert_eq!(out.valid_mask.dims3()?, (b, l, l));
        assert_eq!(out.label_logits.as_ref().unwrap().dims4()?, (b, l, l, c));
        assert_eq!(out.label_probs.as_ref().unwrap().dims4()?, (b, l, l, c));
        assert_eq!(out.present_prob.len(), b);

        // Verify upper-triangular i <= j and width <= max_w = 3
        let valid = out.valid_mask.get(0)?.to_vec2::<u8>()?;
        let pairs = out.pair_logits.get(0)?.to_vec2::<f32>()?;
        for i in 0..l {
            for j in 0..l {
                let expected = j >= i && (j - i + 1) <= max_w;
                assert_eq!(valid[i][j] == 1, expected, "mask mismatch at ({i}, {j})");
                if !expected {
                    assert!((pairs[i][j] - NEG_MASK_VAL).abs() < 1e-3);
                }
            }
        }
        // Batch 1 has tokens 3, 4 masked out
        let valid_b1 = out.valid_mask.get(1)?.to_vec2::<u8>()?;
        assert_eq!(valid_b1[0][3], 0);
        assert_eq!(valid_b1[3][3], 0);

        // Verify cal_span_T = 2.0 calibration on present_prob
        let raw_logits = out.present_logit.to_vec1::<f32>()?;
        for (idx, &logit) in raw_logits.iter().enumerate() {
            let expected_p = sigmoid_f64((logit as f64) / 2.0);
            assert!((out.present_prob[idx] - expected_p).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn task_lora_linear_none_is_exact_zero_diff() -> Result<()> {
        let dev = Device::Cpu;
        let w = Tensor::ones((4, 4), DType::F32, &dev)?;
        let base = Linear::new(w, None);
        let mut lora = TaskLoRALinear::new(base.clone());
        let a = Tensor::ones((2, 4), DType::F32, &dev)?;
        let b = Tensor::ones((4, 2), DType::F32, &dev)?;
        lora.insert_adapter("ner", LoraPair::new(a, b, 2.0)?);

        let x = Tensor::ones((1, 3, 4), DType::F32, &dev)?;
        let y_base = base.forward(&x)?;
        let y_none = lora.forward(&x, None)?;
        let diff = (y_base - y_none)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);

        let y_ner_merged = lora.forward(&x, Some("ner"))?;
        let ner_vals = y_ner_merged.flatten_all()?.to_vec1::<f32>()?;
        assert!(ner_vals[0] > 4.0);

        // Verify pre-merged Linear matches unmerged dynamic LoRA path to <1e-5 in F32 (2D & 3D)
        let mut lora_unmerged = lora.clone();
        lora_unmerged.merged_adapters.clear();
        let y_ner_dyn = lora_unmerged.forward(&x, Some("ner"))?;
        let merge_diff_3d = (&y_ner_merged - &y_ner_dyn)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(merge_diff_3d < 1e-5, "3D merge diff too high: {merge_diff_3d}");

        let x2d = Tensor::from_vec(vec![0.5f32, -1.2, 2.3, 0.7, -0.4, 1.1, 0.2, -0.9], (2, 4), &dev)?;
        let y2_m = lora.forward(&x2d, Some("ner"))?;
        let y2_d = lora_unmerged.forward(&x2d, Some("ner"))?;
        let merge_diff_2d = (y2_m - y2_d)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(merge_diff_2d < 1e-5, "2D merge diff too high: {merge_diff_2d}");
        Ok(())
    }

    #[test]
    fn decode_spans_ascii_and_json_escapable_verbatim() {
        let text = "He said \"hello\"\nand left.";
        let start_b = text.find("\"hello\"").unwrap();
        let end_b = start_b + "\"hello\"".len();
        let cands = vec![SpanCandidate {
            start: start_b,
            end: end_b,
            label: Some("quote".to_string()),
            confidence: 0.91234,
            label_probabilities: None,
        }];
        let ans = decode_spans(
            text,
            &cands,
            &DecodeOptions {
                mode: "custom".to_string(),
                target: "document".to_string(),
                present_prob: 0.95,
                ..Default::default()
            },
        );
        assert_eq!(ans.spans.len(), 1);
        assert_eq!(ans.spans[0].text, "\"hello\"");
        assert_eq!(ans.spans[0].start, 8);
        assert_eq!(ans.spans[0].end, 15);
        assert_eq!(ans.spans[0].utf16_start, None);
        assert_eq!(ans.spans[0].utf16_end, None);
        assert_eq!(ans.spans[0].confidence, 0.9123);
    }

    #[test]
    fn decode_spans_strips_bpe_markers_and_emits_non_bmp_utf16() {
        // "🚀" is 4 UTF-8 bytes, 1 Unicode scalar, 2 UTF-16 code units.
        let text = "🚀 Dr. Maya Lin — $4,200";
        let maya_b = text.find("Maya Lin").unwrap();
        // Simulate BPE 'Ġ' / leading space before "Maya Lin" by starting at " Dr." or " "
        let lead_b = maya_b - 1; // space before Maya
        let cands = vec![SpanCandidate {
            start: lead_b,
            end: maya_b + "Maya Lin".len(),
            label: Some("person".to_string()),
            confidence: 0.9642,
            label_probabilities: None,
        }];
        let ans = decode_spans(
            text,
            &cands,
            &DecodeOptions {
                mode: "ner".to_string(),
                target: "document".to_string(),
                present_prob: 0.99,
                ..Default::default()
            },
        );
        assert_eq!(ans.spans.len(), 1);
        let sp = &ans.spans[0];
        assert_eq!(sp.text, "Maya Lin");
        assert_eq!(sp.start, 6);
        assert_eq!(sp.end, 14);
        assert_eq!(sp.utf16_start, Some(7));
        assert_eq!(sp.utf16_end, Some(15));

        // Direct BPE marker 'Ġ' / '▁' at start of slice
        let bpe_text = "Ġ▁Acme Corp ";
        let bpe_ans = decode_spans(
            bpe_text,
            &[SpanCandidate {
                start: 0,
                end: bpe_text.len(),
                label: Some("org".to_string()),
                confidence: 0.88,
                label_probabilities: None,
            }],
            &DecodeOptions::default(),
        );
        assert_eq!(bpe_ans.spans[0].text, "Acme Corp");
        assert_eq!(bpe_ans.spans[0].start, 2);
        assert_eq!(bpe_ans.spans[0].end, 11);
    }

    #[test]
    fn decode_spans_greedy_nms_and_empty_abstention() {
        let text = "Dr. Maya Lin approved INV-418";
        let cands = vec![
            SpanCandidate {
                start: 0,
                end: 12,
                label: Some("person".to_string()),
                confidence: 0.95,
                label_probabilities: None,
            },
            SpanCandidate {
                start: 4,
                end: 12,
                label: Some("name_part".to_string()),
                confidence: 0.80,
                label_probabilities: None,
            },
            SpanCandidate {
                start: 22,
                end: 29,
                label: Some("invoice_id".to_string()),
                confidence: 0.85,
                label_probabilities: None,
            },
        ];

        // allow_overlap = false -> suppresses "Maya Lin" across labels
        let strict = decode_spans(
            text,
            &cands,
            &DecodeOptions {
                allow_overlap: false,
                ..Default::default()
            },
        );
        assert_eq!(strict.spans.len(), 2);
        assert_eq!(strict.spans[0].text, "Dr. Maya Lin");
        assert_eq!(strict.spans[1].text, "INV-418");

        // allow_overlap = true -> keeps nested distinct label
        let nested = decode_spans(
            text,
            &cands,
            &DecodeOptions {
                allow_overlap: true,
                ..Default::default()
            },
        );
        assert_eq!(nested.spans.len(), 3);

        // High threshold -> empty abstention
        let empty = decode_spans(
            text,
            &cands,
            &DecodeOptions {
                threshold: 0.99,
                present_prob: 0.04,
                ..Default::default()
            },
        );
        assert!(empty.spans.is_empty());
        assert_eq!(empty.present_prob, 0.04);
    }

    #[test]
    fn forward_single_candidates_matches_dense_reference() -> Result<()> {
        let dev = Device::Cpu;
        let (l, d, c, p, max_w) = (6, 16, 3, 8, 4);
        let det = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i as f32) * 0.37 + seed).sin()) * 0.35)
                .collect()
        };
        let mut map = HashMap::new();
        map.insert("start_proj.weight".to_string(), Tensor::from_vec(det(p * d, 1.0), (p, d), &dev)?);
        map.insert("start_proj.bias".to_string(), Tensor::from_vec(det(p, 2.0), (p,), &dev)?);
        map.insert("end_proj.weight".to_string(), Tensor::from_vec(det(p * d, 3.0), (p, d), &dev)?);
        map.insert("end_proj.bias".to_string(), Tensor::from_vec(det(p, 4.0), (p,), &dev)?);
        map.insert("start_out.weight".to_string(), Tensor::from_vec(det(p, 5.0), (1, p), &dev)?);
        map.insert("start_out.bias".to_string(), Tensor::zeros((1,), DType::F32, &dev)?);
        map.insert("end_out.weight".to_string(), Tensor::from_vec(det(p, 6.0), (1, p), &dev)?);
        map.insert("end_out.bias".to_string(), Tensor::zeros((1,), DType::F32, &dev)?);
        map.insert("biaffine".to_string(), Tensor::from_vec(det(p * p, 7.0), (p, p), &dev)?);
        map.insert("width_emb.weight".to_string(), Tensor::from_vec(vec![0.4f32, 0.2, 0.0, -0.2], (max_w, 1), &dev)?);
        map.insert("span_proj.weight".to_string(), Tensor::from_vec(det(p * p, 8.0), (p, p), &dev)?);
        map.insert("label_proj.weight".to_string(), Tensor::from_vec(det(p * d, 9.0), (p, d), &dev)?);
        map.insert("present.weight".to_string(), Tensor::from_vec(det(d + 1, 10.0), (1, d + 1), &dev)?);
        map.insert("present.bias".to_string(), Tensor::from_vec(vec![0.15f32], (1,), &dev)?);
        let cfg = SpanHeadConfig {
            hidden_size: d,
            proj_dim: p,
            max_span_tokens: max_w,
            cal_span_t: 1.25,
            label_scale: 8.0,
        };
        let head = SpanBilinearHead::load(&cfg, VarBuilder::from_tensors(map, DType::F32, &dev))?;

        let h = Tensor::from_vec(det(l * d, 11.0), (1, l, d), &dev)?;
        let e_labels = Tensor::from_vec(det(c * d, 12.0), (1, c, d), &dev)?;
        let offsets = vec![(0, 0), (0, 3), (4, 8), (9, 12), (13, 17), (0, 0)];
        let tok_mask = Tensor::from_vec(vec![0u8, 1, 1, 1, 1, 0], (1, l), &dev)?;
        let labels = vec!["person".to_string(), "org".to_string(), "money".to_string()];

        let ref_out = head.forward(&h, Some(&tok_mask), Some(&e_labels))?;
        let ref_cands = candidates_from_head(&ref_out, &offsets, &labels, 0, 0.40, "ner")?;
        let (fast_p, fast_cands) =
            head.forward_single_candidates(&h, &offsets, Some(&e_labels), &labels, 0.40, "ner")?;

        assert!((ref_out.present_prob[0] - fast_p).abs() < 1e-6);
        assert_eq!(ref_cands.len(), fast_cands.len());
        assert!(!fast_cands.is_empty());
        for (rc, fc) in ref_cands.iter().zip(fast_cands.iter()) {
            assert_eq!((rc.start, rc.end, &rc.label), (fc.start, fc.end, &fc.label));
            assert!((rc.confidence - fc.confidence).abs() < 1e-5);
            let rp = rc.label_probabilities.as_ref().unwrap();
            let fp = fc.label_probabilities.as_ref().unwrap();
            for name in &labels {
                assert!((rp[name] - fp[name]).abs() < 1e-5);
            }
        }
        Ok(())
    }
}
