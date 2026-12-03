use anyhow::{bail, Context, Result};
use candle_core::Tensor;
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

use crate::config::{TokenizerConfig, UltrabertConfig};

pub const QTYPE_CHOICE: usize = 0;
pub const QTYPE_SCORE: usize = 1;
pub const QTYPE_NOUL: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowPolicy {
    Truncate,
    Error,
}

impl OverflowPolicy {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "truncate" | "" => Ok(Self::Truncate),
            "error" => Ok(Self::Error),
            other => bail!("Unsupported on_overflow={other:?}; expected 'truncate' or 'error'."),
        }
    }
}

/// Match `modeling_herb.py:_parsed_state`: JSON-parse stringified dict/list/str states when enabled.
pub fn parsed_state(state: &Value, parse_json_state: bool) -> Value {
    if parse_json_state {
        if let Value::String(ref s) = state {
            let trimmed = s.trim();
            if trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with('"') {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    return parsed;
                }
            }
        }
    }
    state.clone()
}

/// Match `modeling_herb.py:_render_value`: raw string passthrough or sorted-key compact JSON.
/// Because `serde_json` is built WITHOUT `preserve_order`, `serde_json::Map` is a `BTreeMap`,
/// so `serde_json::to_string` produces alphabetically sorted keys with no extra whitespace.
pub fn render_value(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
    }
}

/// Match `modeling_herb.py:_option_orders`: up to `k` distinct canonical permutations (max 4).
pub fn option_orders(n: usize, k: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    if n == 1 {
        return vec![vec![0]];
    }
    let given: Vec<usize> = (0..n).collect();
    let mut rev = given.clone();
    rev.reverse();
    let mid = n / 2;
    let mut rotated = Vec::with_capacity(n);
    rotated.extend_from_slice(&given[mid..]);
    rotated.extend_from_slice(&given[..mid]);
    let mut rot_rev = rotated.clone();
    rot_rev.reverse();

    let limit = k.clamp(1, 4);
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(limit);
    for perm in [given, rev, rotated, rot_rev].into_iter().take(limit) {
        if !out.contains(&perm) {
            out.push(perm);
        }
    }
    out
}

pub struct TokenizerAdapter {
    tokenizer: Tokenizer,
    pub bos_id: Option<u32>,
    pub sep_id: Option<u32>,
    pub pad_id: u32,
}

impl TokenizerAdapter {
    pub fn from_file(
        tokenizer_path: &Path,
        cfg: &UltrabertConfig,
        tok_cfg: &TokenizerConfig,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tokenizer_path.display()))?;

        let bos_id = cfg.bos_token_id.or_else(|| {
            tok_cfg
                .bos_token
                .as_deref()
                .and_then(|t| tokenizer.token_to_id(t))
        });

        let pad_id = cfg
            .pad_token_id
            .or_else(|| {
                tok_cfg
                    .pad_token
                    .as_deref()
                    .and_then(|t| tokenizer.token_to_id(t))
            })
            .unwrap_or(0);

        let sep_id = tok_cfg
            .sep_token
            .as_deref()
            .and_then(|t| tokenizer.token_to_id(t))
            .or_else(|| tokenizer.token_to_id("<|sep|>"))
            .or_else(|| {
                tokenizer
                    .encode("\n", false)
                    .ok()
                    .and_then(|enc| {
                        let ids = enc.get_ids();
                        if ids.len() == 1 {
                            Some(ids[0])
                        } else {
                            None
                        }
                    })
            });

        Ok(Self {
            tokenizer,
            bos_id,
            sep_id,
            pad_id,
        })
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode_fast(text, false)
            .map_err(|e| anyhow::anyhow!("tokenization error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn encode_text_with_special(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode_fast(text, true)
            .map_err(|e| anyhow::anyhow!("tokenization error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn encode_state(&self, state: &Value, parse_json_state: bool) -> Result<Vec<u32>> {
        self.encode_text(&render_state_text(state, parse_json_state))
    }
}

/// Render a JSON/string state payload into the canonical text form passed to the tokenizer.
pub fn render_state_text(state: &Value, parse_json_state: bool) -> String {
    let parsed = parsed_state(state, parse_json_state);
    render_value(&parsed)
}

impl TokenizerAdapter {

    pub fn encode_option_pairs(&self, pairs: &[(String, Option<Value>)]) -> Result<Vec<Vec<u32>>> {
        let mut out = Vec::with_capacity(pairs.len());
        for (opt_id, desc) in pairs {
            let mut map = Map::new();
            map.insert("option_id".to_string(), Value::String(opt_id.clone()));
            if let Some(d) = desc {
                if !d.is_null() {
                    map.insert("description".to_string(), d.clone());
                }
            }
            let rendered = render_value(&Value::Object(map));
            out.push(self.encode_text(&rendered)?);
        }
        Ok(out)
    }

    /// Match `modeling_herb_mm.py:_tokenize_raw_options`: crisp option text without JSON key boilerplate.
    pub fn encode_raw_option_pairs(
        &self,
        pairs: &[(String, Option<Value>)],
        max_o_tok: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let mut out = Vec::with_capacity(pairs.len());
        for (opt_id, desc) in pairs {
            let raw_txt = match desc {
                Some(d) if !d.is_null() => {
                    let rendered = render_value(d);
                    let trimmed = rendered.trim();
                    if trimmed.is_empty() {
                        opt_id.clone()
                    } else {
                        trimmed.to_string()
                    }
                }
                _ => opt_id.clone(),
            };
            let mut ids = self.encode_text(&raw_txt)?;
            ids.truncate(max_o_tok);
            if ids.is_empty() {
                let mut fb = self.encode_text(opt_id)?;
                fb.truncate(16);
                ids = if fb.is_empty() { vec![1] } else { fb };
            }
            out.push(ids);
        }
        Ok(out)
    }
}

/// Shared encoded multimodal prefix + raw encoder grids/sequences attached to one or more `SequencePass`es.
#[derive(Debug, Clone)]
pub struct MediaContext {
    pub prefix: Option<Tensor>,
    pub prefix_len: usize,
    pub vis_grids: Option<Vec<(Tensor, usize, usize)>>,
    /// Projected spatial grid dimensions `(hg, wg, proj_len)` per image so `box` questions
    /// can reuse cached `MediaContext` without re-running SigLIP2 or `vision_projector`.
    pub vis_proj_shapes: Option<Vec<(usize, usize, usize)>>,
    /// Pre-pooled `[80, vis_dim]` (or `[16, vis_dim]`) FP32 visual pyramid grids cached once per image
    /// so multi-question & multi-order passes never re-run CPU pooling matrix build + H2D transfer.
    pub vis_pooled: Option<Vec<Tensor>>,
    /// Lazily cached image-only `SpatialBoxHead` tensors (`vis_proj`, `vis_raw_proj`, `mag_proj`, `coord_emb`)
    /// so repeat `box` requests on the same `MediaContext` skip `prepare_image_static_feats`.
    pub box_static_feats: std::sync::Arc<std::sync::OnceLock<crate::model::box_head::BoxImageStaticFeats>>,
    pub aud_seq: Option<Tensor>,
    pub use_vision: bool,
    pub use_audio: bool,
}

#[derive(Debug, Clone)]
pub struct SequencePass {
    pub input_ids: Vec<u32>,
    pub q_span: (usize, usize),
    pub o_spans: Vec<(usize, usize)>,
    pub q_type_id: usize,
    pub unpadded_len: usize,
    pub truncated: bool,
    pub dropped_state_tokens: usize,
    pub media: Option<Arc<MediaContext>>,
    pub raw_q_ids: Option<Vec<u32>>,
    pub raw_o_ids: Option<Vec<Vec<u32>>>,
    pub adapter: Option<String>,
}

impl SequencePass {
    pub fn prefix_len(&self) -> usize {
        self.media.as_ref().map(|m| m.prefix_len).unwrap_or(0)
    }

    pub fn total_len(&self) -> usize {
        self.prefix_len() + self.unpadded_len
    }

    pub fn use_vision(&self) -> bool {
        self.media.as_ref().map(|m| m.use_vision).unwrap_or(false)
    }

    pub fn use_audio(&self) -> bool {
        self.media.as_ref().map(|m| m.use_audio).unwrap_or(false)
    }

    pub fn shifted_q_span(&self) -> (usize, usize) {
        let m = self.prefix_len();
        (self.q_span.0 + m, self.q_span.1 + m)
    }

    pub fn shifted_o_spans(&self) -> Vec<(usize, usize)> {
        let m = self.prefix_len();
        self.o_spans.iter().map(|&(s, e)| (s + m, e + m)).collect()
    }

    /// Returns the minimal `[start, end)` token range (in prefix-shifted coordinates) covering `q_span` and all `o_spans`.
    pub fn qo_window(&self) -> (usize, usize) {
        let m = self.prefix_len();
        let mut start = self.q_span.0 + m;
        let mut end = self.q_span.1 + m;
        for &(s, e) in &self.o_spans {
            start = start.min(s + m);
            end = end.max(e + m);
        }
        (start, end)
    }

    /// Remove a leading BOS token when moving BOS + state into a shared `StatePrefixKv`.
    /// Shifts `q_span` and `o_spans` left by 1 and updates `unpadded_len`.
    pub fn strip_bos_for_prefix_suffix(&mut self, bos_id: Option<u32>) -> bool {
        let Some(bos) = bos_id else {
            return false;
        };
        if self.input_ids.first() != Some(&bos) || self.q_span.0 == 0 {
            return false;
        }
        if self.o_spans.iter().any(|&(s, _)| s == 0) {
            return false;
        }
        self.input_ids.remove(0);
        self.unpadded_len = self.input_ids.len();
        self.q_span = (self.q_span.0 - 1, self.q_span.1 - 1);
        for os in &mut self.o_spans {
            *os = (os.0 - 1, os.1 - 1);
        }
        true
    }
}

#[allow(clippy::too_many_arguments)]
pub fn assemble_sequence(
    raw_state_ids: &[u32],
    q_ids: &[u32],
    o_ids: &[Vec<u32>],
    q_type_id: usize,
    bos_id: Option<u32>,
    sep_id: Option<u32>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
) -> Result<SequencePass> {
    assemble_sequence_with_media(
        raw_state_ids,
        q_ids,
        o_ids,
        q_type_id,
        bos_id,
        sep_id,
        max_seq_len,
        on_overflow,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn assemble_sequence_with_media(
    raw_state_ids: &[u32],
    q_ids: &[u32],
    o_ids: &[Vec<u32>],
    q_type_id: usize,
    bos_id: Option<u32>,
    sep_id: Option<u32>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
    raw_q_ids: Option<Vec<u32>>,
    raw_o_ids: Option<Vec<Vec<u32>>>,
) -> Result<SequencePass> {
    let media_prefix_len = media.as_ref().map(|m| m.prefix_len).unwrap_or(0);
    let bos_len = usize::from(bos_id.is_some());
    let sep_len = usize::from(sep_id.is_some());
    let qo_len = sep_len + q_ids.len() + o_ids.iter().map(|oi| sep_len + oi.len()).sum::<usize>();
    if media_prefix_len + bos_len + qo_len > max_seq_len {
        bail!(
            "Media prefix ({media_prefix_len}) + question/options ({}) exceed max_seq_len={max_seq_len}.",
            bos_len + qo_len
        );
    }
    let room = max_seq_len - media_prefix_len - bos_len - qo_len;
    let n_state = raw_state_ids.len();
    let truncated = n_state > room;
    let dropped_state_tokens = n_state.saturating_sub(room);
    if truncated && on_overflow == OverflowPolicy::Error {
        bail!(
            "Input ({} tokens) exceeds max_seq_len={max_seq_len} with on_overflow='error' (exceeds maximum context length).",
            media_prefix_len + bos_len + n_state + qo_len
        );
    }
    let trimmed_state = if truncated {
        &raw_state_ids[..room]
    } else {
        raw_state_ids
    };

    let total_len = bos_len + trimmed_state.len() + qo_len;
    let mut input_ids = Vec::with_capacity(total_len);
    if let Some(b) = bos_id {
        input_ids.push(b);
    }
    input_ids.extend_from_slice(trimmed_state);

    let q_start = input_ids.len() + sep_len;
    if let Some(s) = sep_id {
        input_ids.push(s);
    }
    input_ids.extend_from_slice(q_ids);
    let q_span = (q_start, input_ids.len());

    let mut o_spans = Vec::with_capacity(o_ids.len());
    for oi in o_ids {
        let o_start = input_ids.len() + sep_len;
        if let Some(s) = sep_id {
            input_ids.push(s);
        }
        input_ids.extend_from_slice(oi);
        o_spans.push((o_start, input_ids.len()));
    }

    let unpadded_len = input_ids.len();
    Ok(SequencePass {
        input_ids,
        q_span,
        o_spans,
        q_type_id,
        unpadded_len,
        truncated,
        dropped_state_tokens,
        media,
        raw_q_ids,
        raw_o_ids,
        adapter: None,
    })
}

pub fn softmax_f32(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 {
        exps.into_iter().map(|e| e / sum).collect()
    } else {
        vec![1.0 / (logits.len() as f64); logits.len()]
    }
}

#[derive(Debug, Clone)]
pub enum PreparedQuestionMeta {
    Noul {
        input_tokens: usize,
        truncated: bool,
        dropped_state_tokens: usize,
    },
    Choice {
        orig_keys: Vec<String>,
        perm_key_lists: Vec<Vec<String>>,
        input_tokens: usize,
        truncated: bool,
        dropped_state_tokens: usize,
    },
    Score {
        keys: Vec<String>,
        legend: IndexMap<String, Value>,
        input_tokens: usize,
        truncated: bool,
        dropped_state_tokens: usize,
    },
}

impl PreparedQuestionMeta {
    pub fn input_tokens(&self) -> usize {
        match self {
            Self::Noul { input_tokens, .. }
            | Self::Choice { input_tokens, .. }
            | Self::Score { input_tokens, .. } => *input_tokens,
        }
    }

    pub fn is_truncated(&self) -> bool {
        match self {
            Self::Noul { truncated, .. }
            | Self::Choice { truncated, .. }
            | Self::Score { truncated, .. } => *truncated,
        }
    }

    pub fn dropped_state_tokens(&self) -> usize {
        match self {
            Self::Noul {
                dropped_state_tokens,
                ..
            }
            | Self::Choice {
                dropped_state_tokens,
                ..
            }
            | Self::Score {
                dropped_state_tokens,
                ..
            } => *dropped_state_tokens,
        }
    }

    /// Update usage/overflow counters when suffix passes share a separate `prefix_ids` KV.
    pub fn apply_prefix_metrics(
        &mut self,
        prefix_len: usize,
        max_suffix_len: usize,
        is_truncated: bool,
        dropped_tokens: usize,
    ) {
        let total = prefix_len + max_suffix_len;
        match self {
            Self::Noul {
                input_tokens,
                truncated,
                dropped_state_tokens,
            }
            | Self::Choice {
                input_tokens,
                truncated,
                dropped_state_tokens,
                ..
            }
            | Self::Score {
                input_tokens,
                truncated,
                dropped_state_tokens,
                ..
            } => {
                *input_tokens = total;
                *truncated = is_truncated;
                *dropped_state_tokens = dropped_tokens;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_noul_passes(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria_true: Option<&Value>,
    criteria_false: Option<&Value>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    prepare_noul_passes_with_media(
        tok,
        raw_state_ids,
        instructions,
        criteria_true,
        criteria_false,
        max_seq_len,
        on_overflow,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_noul_passes_with_media(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria_true: Option<&Value>,
    criteria_false: Option<&Value>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
    vision_tok_attn: bool,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    let q_text = instructions.map(render_value).unwrap_or_default();
    let q_ids = tok.encode_text(&q_text)?;

    let t_val = criteria_true
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| Value::String("The proposition is true or the answer is yes.".into()));
    let f_val = criteria_false
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| Value::String("The proposition is false or the answer is no.".into()));

    let pairs = vec![
        ("true".to_string(), Some(t_val)),
        ("false".to_string(), Some(f_val)),
    ];
    let o_ids = tok.encode_option_pairs(&pairs)?;

    let need_raw = media
        .as_ref()
        .map(|m| m.vis_grids.is_some() || m.aud_seq.is_some())
        .unwrap_or(false);
    let has_aud = media.as_ref().map(|m| m.aud_seq.is_some()).unwrap_or(false);
    let raw_q_ids = if need_raw {
        let max_q = if vision_tok_attn || has_aud { 160 } else { 48 };
        let mut ids = tok.encode_text_with_special(&q_text)?;
        ids.truncate(max_q);
        if ids.is_empty() {
            ids.push(1);
        }
        Some(ids)
    } else {
        None
    };
    let raw_o_ids = if need_raw {
        let max_o = if vision_tok_attn { 96 } else { 32 };
        Some(tok.encode_raw_option_pairs(&pairs, max_o)?)
    } else {
        None
    };

    let pass = assemble_sequence_with_media(
        raw_state_ids,
        &q_ids,
        &o_ids,
        QTYPE_NOUL,
        tok.bos_id,
        tok.sep_id,
        max_seq_len,
        on_overflow,
        media,
        raw_q_ids,
        raw_o_ids,
    )?;
    let meta = PreparedQuestionMeta::Noul {
        input_tokens: pass.total_len(),
        truncated: pass.truncated,
        dropped_state_tokens: pass.dropped_state_tokens,
    };
    Ok((meta, vec![pass]))
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_choice_passes(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &IndexMap<String, Option<Value>>,
    orders: usize,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    prepare_choice_passes_with_media(
        tok,
        raw_state_ids,
        instructions,
        criteria,
        orders,
        max_seq_len,
        on_overflow,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_choice_passes_with_media(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &IndexMap<String, Option<Value>>,
    orders: usize,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
    vision_tok_attn: bool,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    if criteria.is_empty() {
        bail!("choice criteria must be non-empty");
    }
    let orig_keys: Vec<String> = criteria.keys().cloned().collect();
    let mut sorted_pairs: Vec<(String, Option<Value>)> = criteria
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    sorted_pairs.sort_by(|a, b| a.0.cmp(&b.0));

    let q_text = instructions.map(render_value).unwrap_or_default();
    let q_ids = tok.encode_text(&q_text)?;
    let base_o_ids = tok.encode_option_pairs(&sorted_pairs)?;

    let need_raw = media
        .as_ref()
        .map(|m| m.vis_grids.is_some() || m.aud_seq.is_some())
        .unwrap_or(false);
    let has_aud = media.as_ref().map(|m| m.aud_seq.is_some()).unwrap_or(false);
    let raw_q_ids = if need_raw {
        let max_q = if vision_tok_attn || has_aud { 160 } else { 48 };
        let mut ids = tok.encode_text_with_special(&q_text)?;
        ids.truncate(max_q);
        if ids.is_empty() {
            ids.push(1);
        }
        Some(ids)
    } else {
        None
    };
    let base_raw_o = if need_raw {
        let max_o = if vision_tok_attn { 96 } else { 32 };
        Some(tok.encode_raw_option_pairs(&sorted_pairs, max_o)?)
    } else {
        None
    };

    let perms = option_orders(sorted_pairs.len(), orders);
    let mut passes = Vec::with_capacity(perms.len());
    let mut perm_key_lists = Vec::with_capacity(perms.len());
    let mut max_u_len = 0usize;
    let mut any_trunc = false;
    let mut max_dropped = 0usize;

    for perm in perms {
        let p_o_ids: Vec<Vec<u32>> = perm.iter().map(|&j| base_o_ids[j].clone()).collect();
        let p_raw_o = base_raw_o
            .as_ref()
            .map(|bro| perm.iter().map(|&j| bro[j].clone()).collect());
        let p_keys: Vec<String> = perm.iter().map(|&j| sorted_pairs[j].0.clone()).collect();
        let pass = assemble_sequence_with_media(
            raw_state_ids,
            &q_ids,
            &p_o_ids,
            QTYPE_CHOICE,
            tok.bos_id,
            tok.sep_id,
            max_seq_len,
            on_overflow,
            media.clone(),
            raw_q_ids.clone(),
            p_raw_o,
        )?;
        max_u_len = max_u_len.max(pass.total_len());
        any_trunc |= pass.truncated;
        max_dropped = max_dropped.max(pass.dropped_state_tokens);
        perm_key_lists.push(p_keys);
        passes.push(pass);
    }

    let meta = PreparedQuestionMeta::Choice {
        orig_keys,
        perm_key_lists,
        input_tokens: max_u_len,
        truncated: any_trunc,
        dropped_state_tokens: max_dropped,
    };
    Ok((meta, passes))
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_score_passes(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &[Value],
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    prepare_score_passes_with_media(
        tok,
        raw_state_ids,
        instructions,
        criteria,
        max_seq_len,
        on_overflow,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_score_passes_with_media(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &[Value],
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
    vision_tok_attn: bool,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    if criteria.is_empty() {
        bail!("score criteria must be non-empty");
    }
    let mut pairs = Vec::with_capacity(criteria.len());
    let mut keys = Vec::with_capacity(criteria.len());
    let mut legend = IndexMap::with_capacity(criteria.len());
    for (i, item) in criteria.iter().enumerate() {
        let k = i.to_string();
        keys.push(k.clone());
        legend.insert(k.clone(), item.clone());
        pairs.push((k, Some(item.clone())));
    }

    let q_text = instructions.map(render_value).unwrap_or_default();
    let q_ids = tok.encode_text(&q_text)?;
    let o_ids = tok.encode_option_pairs(&pairs)?;

    let need_raw = media
        .as_ref()
        .map(|m| m.vis_grids.is_some() || m.aud_seq.is_some())
        .unwrap_or(false);
    let has_aud = media.as_ref().map(|m| m.aud_seq.is_some()).unwrap_or(false);
    let raw_q_ids = if need_raw {
        let max_q = if vision_tok_attn || has_aud { 160 } else { 48 };
        let mut ids = tok.encode_text_with_special(&q_text)?;
        ids.truncate(max_q);
        if ids.is_empty() {
            ids.push(1);
        }
        Some(ids)
    } else {
        None
    };
    let raw_o_ids = if need_raw {
        let max_o = if vision_tok_attn { 96 } else { 32 };
        Some(tok.encode_raw_option_pairs(&pairs, max_o)?)
    } else {
        None
    };

    let pass = assemble_sequence_with_media(
        raw_state_ids,
        &q_ids,
        &o_ids,
        QTYPE_SCORE,
        tok.bos_id,
        tok.sep_id,
        max_seq_len,
        on_overflow,
        media,
        raw_q_ids,
        raw_o_ids,
    )?;

    let meta = PreparedQuestionMeta::Score {
        keys,
        legend,
        input_tokens: pass.total_len(),
        truncated: pass.truncated,
        dropped_state_tokens: pass.dropped_state_tokens,
    };
    Ok((meta, vec![pass]))
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_score_passes_from_map(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &IndexMap<String, Option<Value>>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    prepare_score_passes_from_map_with_media(
        tok,
        raw_state_ids,
        instructions,
        criteria,
        max_seq_len,
        on_overflow,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_score_passes_from_map_with_media(
    tok: &TokenizerAdapter,
    raw_state_ids: &[u32],
    instructions: Option<&Value>,
    criteria: &IndexMap<String, Option<Value>>,
    max_seq_len: usize,
    on_overflow: OverflowPolicy,
    media: Option<Arc<MediaContext>>,
    vision_tok_attn: bool,
) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
    if criteria.is_empty() {
        bail!("score levels must be non-empty");
    }
    let mut pairs = Vec::with_capacity(criteria.len());
    let mut keys = Vec::with_capacity(criteria.len());
    let mut legend = IndexMap::with_capacity(criteria.len());
    for (k, v) in criteria {
        keys.push(k.clone());
        legend.insert(k.clone(), v.clone().unwrap_or(Value::Null));
        pairs.push((k.clone(), v.clone()));
    }

    let q_text = instructions.map(render_value).unwrap_or_default();
    let q_ids = tok.encode_text(&q_text)?;
    let o_ids = tok.encode_option_pairs(&pairs)?;

    let need_raw = media
        .as_ref()
        .map(|m| m.vis_grids.is_some() || m.aud_seq.is_some())
        .unwrap_or(false);
    let has_aud = media.as_ref().map(|m| m.aud_seq.is_some()).unwrap_or(false);
    let raw_q_ids = if need_raw {
        let max_q = if vision_tok_attn || has_aud { 160 } else { 48 };
        let mut ids = tok.encode_text_with_special(&q_text)?;
        ids.truncate(max_q);
        if ids.is_empty() {
            ids.push(1);
        }
        Some(ids)
    } else {
        None
    };
    let raw_o_ids = if need_raw {
        let max_o = if vision_tok_attn { 96 } else { 32 };
        Some(tok.encode_raw_option_pairs(&pairs, max_o)?)
    } else {
        None
    };

    let pass = assemble_sequence_with_media(
        raw_state_ids,
        &q_ids,
        &o_ids,
        QTYPE_SCORE,
        tok.bos_id,
        tok.sep_id,
        max_seq_len,
        on_overflow,
        media,
        raw_q_ids,
        raw_o_ids,
    )?;

    let meta = PreparedQuestionMeta::Score {
        keys,
        legend,
        input_tokens: pass.total_len(),
        truncated: pass.truncated,
        dropped_state_tokens: pass.dropped_state_tokens,
    };
    Ok((meta, vec![pass]))
}

/// Formats a single decision result matching `HerbForDecisions._format_question_result`
/// (used by legacy `/`, `/v1/decide`, `/v1/choose`, `/v1/verify`, `/v1/score`, `/v1/ask_many`, `/v1/decide_batch`).
pub fn format_legacy_answer(
    meta: &PreparedQuestionMeta,
    logits_slice: &[Vec<f32>],
) -> Result<Value> {
    match meta {
        PreparedQuestionMeta::Noul {
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let logits = logits_slice.first().context("missing noul logits")?;
            let probs = softmax_f32(logits);
            let p_true = probs.first().copied().unwrap_or(0.5);
            let p_false = probs.get(1).copied().unwrap_or(1.0 - p_true);
            Ok(serde_json::json!({
                "type": "noul",
                "value": p_true >= p_false,
                "probabilities": { "true": p_true, "false": p_false },
                "truncated": truncated,
                "dropped_state_tokens": dropped_state_tokens,
                "input_tokens": input_tokens,
            }))
        }
        PreparedQuestionMeta::Choice {
            orig_keys,
            perm_key_lists,
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let mut accum: IndexMap<String, f64> =
                orig_keys.iter().map(|k| (k.clone(), 0.0)).collect();
            let n_runs = perm_key_lists.len().min(logits_slice.len()).max(1) as f64;
            for (p_keys, logits) in perm_key_lists.iter().zip(logits_slice.iter()) {
                let probs = softmax_f32(logits);
                for (k, p) in p_keys.iter().zip(probs.iter()) {
                    if let Some(slot) = accum.get_mut(k) {
                        *slot += *p / n_runs;
                    }
                }
            }
            let tot: f64 = accum.values().sum();
            if tot > 0.0 {
                for v in accum.values_mut() {
                    *v /= tot;
                }
            }
            let best_key = accum
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k.clone())
                .unwrap_or_default();
            let mut probs_obj = Map::new();
            for (k, v) in &accum {
                probs_obj.insert(k.clone(), Value::from(*v));
            }
            Ok(serde_json::json!({
                "type": "choice",
                "choice": best_key,
                "probabilities": Value::Object(probs_obj),
                "truncated": truncated,
                "dropped_state_tokens": dropped_state_tokens,
                "input_tokens": input_tokens,
            }))
        }
        PreparedQuestionMeta::Score {
            keys,
            input_tokens,
            truncated,
            dropped_state_tokens,
            ..
        } => {
            let logits = logits_slice.first().context("missing score logits")?;
            let probs = softmax_f32(logits);
            let best_idx = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let best_key = keys.get(best_idx).cloned().unwrap_or_else(|| best_idx.to_string());
            let mut expected = 0.0f64;
            let mut all_numeric = true;
            for (k, &p) in keys.iter().zip(probs.iter()) {
                if let Ok(kf) = k.parse::<f64>() {
                    expected += kf * p;
                } else {
                    all_numeric = false;
                    break;
                }
            }
            if !all_numeric {
                expected = probs
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (i as f64) * p)
                    .sum();
            }
            let mut probs_obj = Map::new();
            for (k, &p) in keys.iter().zip(probs.iter()) {
                probs_obj.insert(k.clone(), Value::from(p));
            }
            Ok(serde_json::json!({
                "type": "score",
                "score": best_key,
                "expected": expected,
                "probabilities": Value::Object(probs_obj),
                "truncated": truncated,
                "dropped_state_tokens": dropped_state_tokens,
                "input_tokens": input_tokens,
            }))
        }
    }
}

pub fn format_systemone_answer(
    meta: &PreparedQuestionMeta,
    logits_slice: &[Vec<f32>],
    strict: bool,
) -> Result<Value> {
    match meta {
        PreparedQuestionMeta::Noul {
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let logits = logits_slice
                .first()
                .context("missing noul logits")?;
            let probs = softmax_f32(logits);
            let p_true = probs.first().copied().unwrap_or(0.5);
            let p_false = probs.get(1).copied().unwrap_or(1.0 - p_true);
            if strict {
                Ok(serde_json::json!({
                    "type": "noul",
                    "noul": p_true,
                }))
            } else {
                Ok(serde_json::json!({
                    "type": "noul",
                    "noul": p_true,
                    "value": p_true >= p_false,
                    "probabilities": { "true": p_true, "false": p_false },
                    "truncated": truncated,
                    "dropped_state_tokens": dropped_state_tokens,
                    "input_tokens": input_tokens,
                }))
            }
        }
        PreparedQuestionMeta::Choice {
            orig_keys,
            perm_key_lists,
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let mut accum: IndexMap<String, f64> =
                orig_keys.iter().map(|k| (k.clone(), 0.0)).collect();
            let n_runs = perm_key_lists.len().min(logits_slice.len()).max(1) as f64;
            for (p_keys, logits) in perm_key_lists.iter().zip(logits_slice.iter()) {
                let probs = softmax_f32(logits);
                for (k, p) in p_keys.iter().zip(probs.iter()) {
                    if let Some(slot) = accum.get_mut(k) {
                        *slot += *p / n_runs;
                    }
                }
            }
            let tot: f64 = accum.values().sum();
            if tot > 0.0 {
                for v in accum.values_mut() {
                    *v /= tot;
                }
            }
            let (best_key, best_p) = accum
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, &v)| (k.clone(), v))
                .unwrap_or_default();
            let n_opts = accum.len();
            let confidence = if n_opts <= 1 {
                1.0
            } else {
                let inv = 1.0 / (n_opts as f64);
                ((best_p - inv) / (1.0 - inv)).max(0.0)
            };

            let mut probs_obj = Map::new();
            for (k, v) in &accum {
                probs_obj.insert(k.clone(), Value::from(*v));
            }

            if strict {
                Ok(serde_json::json!({
                    "type": "choice",
                    "choice": best_key,
                    "confidence": confidence,
                    "probabilities": Value::Object(probs_obj),
                }))
            } else {
                Ok(serde_json::json!({
                    "type": "choice",
                    "choice": best_key,
                    "confidence": confidence,
                    "probabilities": Value::Object(probs_obj),
                    "truncated": truncated,
                    "dropped_state_tokens": dropped_state_tokens,
                    "input_tokens": input_tokens,
                }))
            }
        }
        PreparedQuestionMeta::Score {
            keys,
            legend,
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let logits = logits_slice.first().context("missing score logits")?;
            let probs = softmax_f32(logits);
            let n = probs.len();
            let expected: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as f64) * p)
                .sum();
            let confidence = if n <= 1 {
                1.0
            } else {
                let best_idx = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let dist: f64 = probs
                    .iter()
                    .enumerate()
                    .map(|(lvl, &p)| p * ((lvl as f64) - (best_idx as f64)).abs())
                    .sum();
                let mid = ((n - 1) as f64) / 2.0;
                let uniform_dist: f64 = (0..n)
                    .map(|lvl| ((lvl as f64) - mid).abs())
                    .sum::<f64>()
                    / (n as f64);
                if uniform_dist <= 0.0 {
                    1.0
                } else {
                    (1.0 - dist / uniform_dist).max(0.0)
                }
            };

            let mut probs_obj = Map::new();
            for (k, &p) in keys.iter().zip(probs.iter()) {
                probs_obj.insert(k.clone(), Value::from(p));
            }
            let mut legend_obj = Map::new();
            for (k, v) in legend {
                legend_obj.insert(k.clone(), v.clone());
            }

            if strict {
                Ok(serde_json::json!({
                    "type": "score",
                    "score": expected,
                    "confidence": confidence,
                    "legend": Value::Object(legend_obj),
                    "probabilities": Value::Object(probs_obj),
                }))
            } else {
                Ok(serde_json::json!({
                    "type": "score",
                    "score": expected,
                    "expected": expected,
                    "confidence": confidence,
                    "legend": Value::Object(legend_obj),
                    "probabilities": Value::Object(probs_obj),
                    "truncated": truncated,
                    "dropped_state_tokens": dropped_state_tokens,
                    "input_tokens": input_tokens,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_value_sorted_compact() {
        let v = serde_json::json!({"b": 2, "a": {"z": 1, "c": "hi"}});
        assert_eq!(render_value(&v), r#"{"a":{"c":"hi","z":1},"b":2}"#);
        assert_eq!(render_value(&Value::String("raw text".into())), "raw text");
    }

    #[test]
    fn test_parsed_state_json_string() {
        let s = Value::String(r#"{"z": 1, "a": 2}"#.into());
        assert_eq!(render_value(&parsed_state(&s, true)), r#"{"a":2,"z":1}"#);
        let plain = Value::String("not json".into());
        assert_eq!(render_value(&parsed_state(&plain, true)), "not json");
    }

    #[test]
    fn test_option_orders_matches_python() {
        assert_eq!(option_orders(3, 1), vec![vec![0, 1, 2]]);
        assert_eq!(
            option_orders(3, 4),
            vec![vec![0, 1, 2], vec![2, 1, 0], vec![1, 2, 0], vec![0, 2, 1]]
        );
        assert_eq!(option_orders(2, 4), vec![vec![0, 1], vec![1, 0]]);
    }

    #[test]
    fn test_typesafe_example_confidence_math() {
        // Choice example: {angry: 0.15, calm: 0.8, excited: 0.05} -> confidence = 0.7
        let logits = vec![vec![0.15f32.ln(), 0.8f32.ln(), 0.05f32.ln()]];
        let meta = PreparedQuestionMeta::Choice {
            orig_keys: vec!["angry".into(), "calm".into(), "excited".into()],
            perm_key_lists: vec![vec!["angry".into(), "calm".into(), "excited".into()]],
            input_tokens: 10,
            truncated: false,
            dropped_state_tokens: 0,
        };
        let ans = format_systemone_answer(&meta, &logits, true).unwrap();
        assert_eq!(ans["choice"], "calm");
        assert!((ans["confidence"].as_f64().unwrap() - 0.7).abs() < 1e-6);

        // Score example: {0: 0.1, 1: 0.1, 2: 0.8} -> score = 1.7, confidence = 0.55
        let s_logits = vec![vec![0.1f32.ln(), 0.1f32.ln(), 0.8f32.ln()]];
        let mut legend = IndexMap::new();
        legend.insert("0".into(), Value::String("Can wait".into()));
        legend.insert("1".into(), Value::String("This week".into()));
        legend.insert("2".into(), Value::String("Today".into()));
        let s_meta = PreparedQuestionMeta::Score {
            keys: vec!["0".into(), "1".into(), "2".into()],
            legend,
            input_tokens: 10,
            truncated: false,
            dropped_state_tokens: 0,
        };
        let s_ans = format_systemone_answer(&s_meta, &s_logits, true).unwrap();
        assert!((s_ans["score"].as_f64().unwrap() - 1.7).abs() < 1e-6);
        assert!((s_ans["confidence"].as_f64().unwrap() - 0.55).abs() < 1e-6);
    }

    #[test]
    fn test_strip_bos_for_prefix_suffix_matches_full_sequence() {
        let state = vec![10u32, 11, 12, 13];
        let q = vec![20u32, 21];
        let opts = vec![vec![30u32], vec![31u32, 32]];
        let bos = Some(1u32);
        let sep = Some(2u32);

        let full = assemble_sequence(&state, &q, &opts, QTYPE_CHOICE, bos, sep, 64, OverflowPolicy::Truncate).unwrap();
        let mut suffix = assemble_sequence(&[], &q, &opts, QTYPE_CHOICE, bos, sep, 64, OverflowPolicy::Truncate).unwrap();
        assert!(suffix.strip_bos_for_prefix_suffix(bos));

        let mut prefix_ids = vec![bos.unwrap()];
        prefix_ids.extend_from_slice(&state);
        let mut combined = prefix_ids.clone();
        combined.extend_from_slice(&suffix.input_ids);

        assert_eq!(combined, full.input_ids);
        assert_eq!(
            (suffix.q_span.0 + prefix_ids.len(), suffix.q_span.1 + prefix_ids.len()),
            full.q_span
        );
        let shifted_o: Vec<(usize, usize)> = suffix
            .o_spans
            .iter()
            .map(|&(s, e)| (s + prefix_ids.len(), e + prefix_ids.len()))
            .collect();
        assert_eq!(shifted_o, full.o_spans);

        // No-op when bos_id is None
        let mut nobos = assemble_sequence(&[], &q, &opts, QTYPE_NOUL, None, sep, 64, OverflowPolicy::Truncate).unwrap();
        assert!(!nobos.strip_bos_for_prefix_suffix(None));
        assert_eq!(nobos.q_span, (1, 3));

        let mut meta = PreparedQuestionMeta::Noul {
            input_tokens: 0,
            truncated: false,
            dropped_state_tokens: 0,
        };
        meta.apply_prefix_metrics(prefix_ids.len(), suffix.unpadded_len, true, 7);
        assert_eq!(meta.input_tokens(), full.unpadded_len);
        assert!(meta.is_truncated());
        assert_eq!(meta.dropped_state_tokens(), 7);
    }
}
