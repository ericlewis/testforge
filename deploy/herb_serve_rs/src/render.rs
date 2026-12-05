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

pub const EG2_DEFAULT_IMAGE_TOKEN: &str = "<|image|>";
pub const EG2_DEFAULT_AUDIO_TOKEN: &str = "<|audio|>";

fn is_eg2_image_tag(inner: &str) -> bool {
    if inner.eq_ignore_ascii_case("image")
        || inner.eq_ignore_ascii_case("photo")
        || inner.eq_ignore_ascii_case("img")
        || inner.eq_ignore_ascii_case("scene")
        || inner.eq_ignore_ascii_case("target")
        || inner.eq_ignore_ascii_case("exemplar")
        || inner.eq_ignore_ascii_case("ref")
        || inner.eq_ignore_ascii_case("asset_key")
        || inner.eq_ignore_ascii_case("visual")
        || inner.eq_ignore_ascii_case("picture")
    {
        return true;
    }
    if inner.len() > 4 && inner[..4].eq_ignore_ascii_case("img_") {
        return inner[4..].bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn is_eg2_audio_tag(inner: &str) -> bool {
    inner.eq_ignore_ascii_case("audio")
        || inner.eq_ignore_ascii_case("wav")
        || inner.eq_ignore_ascii_case("clip")
        || inner.eq_ignore_ascii_case("sound")
}

fn replace_media_placeholders_limited(
    text: &str,
    is_audio: bool,
    token: &str,
    max_count: usize,
) -> (String, usize) {
    if max_count == 0 || text.is_empty() {
        return (text.to_string(), 0);
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut used = 0usize;
    let mut i = 0usize;
    let bracket_pat = if is_audio { "[audio]" } else { "[image]" };

    while i < bytes.len() {
        if used < max_count && bytes[i] == b'<' {
            let mut close = None;
            let search_end = (i + 32).min(bytes.len());
            let mut j = i + 1;
            while j < search_end {
                if bytes[j] == b'<' || bytes[j] == b'\n' {
                    break;
                }
                if bytes[j] == b'>' {
                    close = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_idx) = close {
                if text.is_char_boundary(i + 1) && text.is_char_boundary(end_idx) {
                    let inner = &text[i + 1..end_idx];
                    let matched = if is_audio {
                        is_eg2_audio_tag(inner)
                    } else {
                        is_eg2_image_tag(inner)
                    };
                    if matched {
                        out.push_str(token);
                        used += 1;
                        i = end_idx + 1;
                        continue;
                    }
                }
            }
        } else if used < max_count
            && bytes[i] == b'['
            && i + bracket_pat.len() <= bytes.len()
            && text.is_char_boundary(i + bracket_pat.len())
            && text[i..i + bracket_pat.len()].eq_ignore_ascii_case(bracket_pat)
        {
            out.push_str(token);
            used += 1;
            i += bracket_pat.len();
            continue;
        } else if used < max_count && bytes[i] == b'[' {
            let prefix = if is_audio { "[audio " } else { "[image " };
            if i + prefix.len() < bytes.len()
                && text.is_char_boundary(i + prefix.len())
                && text[i..i + prefix.len()].eq_ignore_ascii_case(prefix)
            {
                let mut k = i + prefix.len();
                let mut has_digit = false;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    has_digit = true;
                    k += 1;
                }
                if has_digit && k < bytes.len() && bytes[k] == b']' {
                    out.push_str(token);
                    used += 1;
                    i = k + 1;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, used)
}

/// Canonical `(slot_key, option_text)` pairs matching `herb_embeddinggemma2.py:ordered_option_pairs`.
///
/// For `noul`, canonical EG2 ordering is `["false", "true"]` (`R1`: resolve `p_true` strictly by key).
pub fn eg2_ordered_option_pairs(
    options: &IndexMap<String, Value>,
    kind: &str,
) -> Vec<(String, String)> {
    let raw: Vec<(String, String)> = options
        .iter()
        .map(|(k, v)| (k.clone(), render_value(v)))
        .collect();
    let kind_norm = kind.trim().to_ascii_lowercase();
    if kind_norm == "noul" {
        let false_pair = raw.iter().find(|(k, _)| k.eq_ignore_ascii_case("false"));
        let true_pair = raw.iter().find(|(k, _)| k.eq_ignore_ascii_case("true"));
        if raw.len() == 2 {
            if let (Some(fp), Some(tp)) = (false_pair, true_pair) {
                return vec![fp.clone(), tp.clone()];
            }
        }
        return raw;
    }
    if kind_norm == "score" {
        return raw;
    }
    let mut sorted = raw;
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    sorted
}

/// Rendered EG2 prompt matching `herb_embeddinggemma2.py:format_eg2_prompt` (`\nQuestion: ...\nOptions:\n- k: v`).
///
/// Byte spans match Rust `tokenizers::Encoding::get_offsets()` directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eg2RenderedPrompt {
    pub full_prompt: String,
    pub suffix: String,
    pub q_char_span: (usize, usize),
    pub opt_char_spans: Vec<(usize, usize)>,
    pub opt_keys: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Eg2PromptRenderer {
    pub image_token: String,
    pub audio_token: String,
}

impl Default for Eg2PromptRenderer {
    fn default() -> Self {
        Self {
            image_token: EG2_DEFAULT_IMAGE_TOKEN.to_string(),
            audio_token: EG2_DEFAULT_AUDIO_TOKEN.to_string(),
        }
    }
}

impl Eg2PromptRenderer {
    pub fn new(image_token: impl Into<String>, audio_token: impl Into<String>) -> Self {
        Self {
            image_token: image_token.into(),
            audio_token: audio_token.into(),
        }
    }

    pub fn render_prompt(
        &self,
        state: Option<&Value>,
        question: &str,
        options: &IndexMap<String, Value>,
        kind: &str,
        num_images: usize,
        num_audios: usize,
    ) -> Eg2RenderedPrompt {
        let opt_pairs = eg2_ordered_option_pairs(options, kind);
        self.render_prompt_with_pairs(state, question, &opt_pairs, num_images, num_audios)
    }

    pub fn render_prompt_with_pairs(
        &self,
        state: Option<&Value>,
        question: &str,
        opt_pairs: &[(String, String)],
        num_images: usize,
        num_audios: usize,
    ) -> Eg2RenderedPrompt {
        let state_raw = state
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default()
            .trim()
            .to_string();
        let (state_img, img_used_s) =
            replace_media_placeholders_limited(&state_raw, false, &self.image_token, num_images);
        let (state_str, aud_used_s) =
            replace_media_placeholders_limited(&state_img, true, &self.audio_token, num_audios);

        let q_raw = question.trim();
        let (q_img, q_img_used) = replace_media_placeholders_limited(
            q_raw,
            false,
            &self.image_token,
            num_images.saturating_sub(img_used_s),
        );
        let img_used = img_used_s + q_img_used;
        let (q_clean, q_aud_used) = replace_media_placeholders_limited(
            &q_img,
            true,
            &self.audio_token,
            num_audios.saturating_sub(aud_used_s),
        );
        let aud_used = aud_used_s + q_aud_used;

        let mut missing_prefix: Vec<&str> = Vec::new();
        for _ in img_used..num_images {
            missing_prefix.push(&self.image_token);
        }
        for _ in aud_used..num_audios {
            missing_prefix.push(&self.audio_token);
        }

        let mut prefix_parts: Vec<String> = Vec::new();
        if !missing_prefix.is_empty() {
            prefix_parts.push(missing_prefix.join(" "));
        }
        if !state_str.is_empty() {
            prefix_parts.push(state_str);
        }
        let prefix = prefix_parts.join("\n");

        let opt_keys: Vec<String> = opt_pairs.iter().map(|(k, _)| k.clone()).collect();

        let mut suffix = String::from("\nQuestion: ");
        let q_c_start = suffix.len();
        suffix.push_str(&q_clean);
        let q_c_end = suffix.len();
        suffix.push_str("\nOptions:");

        let mut opt_c_spans: Vec<(usize, usize)> = Vec::with_capacity(opt_pairs.len());
        for (k, v) in opt_pairs {
            suffix.push_str("\n- ");
            suffix.push_str(k);
            suffix.push_str(": ");
            let os = suffix.len();
            if v.is_empty() {
                suffix.push_str(k);
            } else {
                suffix.push_str(v);
            }
            let oe = suffix.len();
            opt_c_spans.push((os, oe));
        }

        if prefix.is_empty() {
            let trimmed = suffix.trim_start_matches('\n').to_string();
            let shift = suffix.len() - trimmed.len();
            Eg2RenderedPrompt {
                full_prompt: trimmed.clone(),
                suffix: trimmed,
                q_char_span: (q_c_start - shift, q_c_end - shift),
                opt_char_spans: opt_c_spans
                    .into_iter()
                    .map(|(a, b)| (a - shift, b - shift))
                    .collect(),
                opt_keys,
            }
        } else {
            let full_prompt = format!("{prefix}{suffix}");
            Eg2RenderedPrompt {
                full_prompt,
                suffix,
                q_char_span: (q_c_start, q_c_end),
                opt_char_spans: opt_c_spans,
                opt_keys,
            }
        }
    }

    pub fn render_noul(
        &self,
        state: Option<&Value>,
        instructions: Option<&Value>,
        criteria_true: Option<&Value>,
        criteria_false: Option<&Value>,
        num_images: usize,
        num_audios: usize,
    ) -> Eg2RenderedPrompt {
        let q_text = instructions
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let t_val = criteria_true
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| Value::String("The proposition is true or the answer is yes.".into()));
        let f_val = criteria_false
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| Value::String("The proposition is false or the answer is no.".into()));
        let mut options = IndexMap::new();
        options.insert("false".to_string(), f_val);
        options.insert("true".to_string(), t_val);
        self.render_prompt(state, &q_text, &options, "noul", num_images, num_audios)
    }

    /// Expand `<|image|>` and `<|audio|>` placeholders into `<|image><|image|>...<image|>` / `<|audio><|audio|>...<audio|>`
    /// across both prefix and suffix while preserving exact `q_char_span` and `opt_char_spans` byte offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_with_media(
        &self,
        rendered: &Eg2RenderedPrompt,
        img_token_counts: &[usize],
        aud_token_counts: &[usize],
        boi_token: &str,
        eoi_token: &str,
        boa_token: &str,
        eoa_token: &str,
    ) -> Eg2RenderedPrompt {
        let img_tok = self.image_token.as_str();
        let aud_tok = self.audio_token.as_str();
        let prefix_len = rendered.full_prompt.len().saturating_sub(rendered.suffix.len());
        let prefix_src = &rendered.full_prompt[..prefix_len];
        let suffix_src = rendered.suffix.as_str();

        let mut img_cursor = 0usize;
        let mut aud_cursor = 0usize;

        let mut expand_seg = |seg: &str| -> (String, Vec<usize>) {
            let mut out = String::with_capacity(seg.len() + 64);
            let mut offset_map = vec![0usize; seg.len() + 1];
            let mut i = 0usize;
            while i < seg.len() {
                offset_map[i] = out.len();
                if !img_tok.is_empty() && seg[i..].starts_with(img_tok) && img_cursor < img_token_counts.len() {
                    let n = img_token_counts[img_cursor];
                    img_cursor += 1;
                    out.push_str(boi_token);
                    for _ in 0..n {
                        out.push_str(img_tok);
                    }
                    out.push_str(eoi_token);
                    let end = i + img_tok.len();
                    for slot in &mut offset_map[i + 1..end] {
                        *slot = out.len();
                    }
                    i = end;
                    continue;
                }
                if !aud_tok.is_empty() && seg[i..].starts_with(aud_tok) && aud_cursor < aud_token_counts.len() {
                    let n = aud_token_counts[aud_cursor];
                    aud_cursor += 1;
                    out.push_str(boa_token);
                    for _ in 0..n {
                        out.push_str(aud_tok);
                    }
                    out.push_str(eoa_token);
                    let end = i + aud_tok.len();
                    for slot in &mut offset_map[i + 1..end] {
                        *slot = out.len();
                    }
                    i = end;
                    continue;
                }
                let ch = seg[i..].chars().next().unwrap();
                let ch_len = ch.len_utf8();
                out.push(ch);
                for slot in &mut offset_map[i + 1..i + ch_len] {
                    *slot = out.len();
                }
                i += ch_len;
            }
            offset_map[seg.len()] = out.len();
            (out, offset_map)
        };

        let (prefix_exp, _) = expand_seg(prefix_src);
        let (suffix_exp, suf_map) = expand_seg(suffix_src);
        let suf_exp_len = suffix_exp.len();
        let map_span = |(s, e): (usize, usize)| -> (usize, usize) {
            let ms = suf_map.get(s.min(suffix_src.len())).copied().unwrap_or(suf_exp_len);
            let me = suf_map.get(e.min(suffix_src.len())).copied().unwrap_or(suf_exp_len);
            (ms, me)
        };
        let full_prompt = format!("{prefix_exp}{suffix_exp}");
        Eg2RenderedPrompt {
            full_prompt,
            suffix: suffix_exp,
            q_char_span: map_span(rendered.q_char_span),
            opt_char_spans: rendered.opt_char_spans.iter().copied().map(map_span).collect(),
            opt_keys: rendered.opt_keys.clone(),
        }
    }

    /// Map suffix byte offsets onto post-media-expansion token indices (`extract_spans_from_offsets`).
    pub fn map_suffix_spans_from_offsets(
        offsets: &[(usize, usize)],
        seq_len: usize,
        suffix_len_bytes: usize,
        q_char_span: (usize, usize),
        opt_char_spans: &[(usize, usize)],
    ) -> ((usize, usize), Vec<(usize, usize)>) {
        let max_char = offsets.iter().map(|&(_, b)| b).max().unwrap_or(0);
        let suffix_base = max_char.saturating_sub(suffix_len_bytes);

        let to_tok = |cs: usize, ce: usize| -> (usize, usize) {
            let gc_s = suffix_base + cs;
            let gc_e = suffix_base + ce;
            let mut toks = Vec::new();
            for (idx, &(ts, te)) in offsets.iter().enumerate() {
                if te > ts && te > gc_s && ts < gc_e {
                    toks.push(idx);
                }
            }
            if let (Some(&first), Some(&last)) = (toks.first(), toks.last()) {
                return (first, last + 1);
            }
            let real_last = offsets
                .iter()
                .enumerate()
                .rev()
                .find(|&(_, &(ts, te))| te > ts)
                .map(|(idx, _)| idx);
            if let Some(last) = real_last {
                return (last, last + 1);
            }
            (seq_len.saturating_sub(2), seq_len.saturating_sub(1).max(1))
        };

        let q_tok = to_tok(q_char_span.0, q_char_span.1);
        let o_toks = opt_char_spans.iter().map(|&(a, b)| to_tok(a, b)).collect();
        (q_tok, o_toks)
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
    pub fn from_raw(
        tokenizer: Tokenizer,
        bos_id: Option<u32>,
        sep_id: Option<u32>,
        pad_id: u32,
    ) -> Self {
        Self {
            tokenizer,
            bos_id,
            sep_id,
            pad_id,
        }
    }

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
    pub eg2_image_embeds: Vec<Tensor>,
    pub eg2_audio_embeds: Vec<Tensor>,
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
    Eg2Noul {
        option_keys: Vec<String>,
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
            | Self::Eg2Noul { input_tokens, .. }
            | Self::Choice { input_tokens, .. }
            | Self::Score { input_tokens, .. } => *input_tokens,
        }
    }

    pub fn is_truncated(&self) -> bool {
        match self {
            Self::Noul { truncated, .. }
            | Self::Eg2Noul { truncated, .. }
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
            | Self::Eg2Noul {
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
            | Self::Eg2Noul {
                input_tokens,
                truncated,
                dropped_state_tokens,
                ..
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
        PreparedQuestionMeta::Eg2Noul {
            option_keys,
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => {
            let logits = logits_slice.first().context("missing noul logits")?;
            let probs = softmax_f32(logits);
            let (p_true, p_false) = resolve_noul_p_true(option_keys, &probs);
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

pub fn resolve_noul_p_true(option_keys: &[String], probs: &[f64]) -> (f64, f64) {
    let true_idx = option_keys
        .iter()
        .position(|k| k.trim().eq_ignore_ascii_case("true"));
    let false_idx = option_keys
        .iter()
        .position(|k| k.trim().eq_ignore_ascii_case("false"));
    if let Some(ti) = true_idx {
        if let Some(&pt) = probs.get(ti) {
            let pf = false_idx
                .and_then(|fi| probs.get(fi).copied())
                .unwrap_or(1.0 - pt);
            return (pt, pf);
        }
    }
    if let Some(fi) = false_idx {
        if let Some(&pf) = probs.get(fi) {
            return (1.0 - pf, pf);
        }
    }
    let pt = probs.first().copied().unwrap_or(0.5);
    let pf = probs.get(1).copied().unwrap_or(1.0 - pt);
    (pt, pf)
}

pub fn format_eg2_noul_answer(
    option_keys: &[String],
    logits: &[f32],
    input_tokens: usize,
    truncated: bool,
    dropped_state_tokens: usize,
    strict: bool,
) -> Result<Value> {
    if logits.is_empty() {
        bail!("missing EG2 noul logits");
    }
    let probs = softmax_f32(logits);
    let (p_true, p_false) = resolve_noul_p_true(option_keys, &probs);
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
            let default_keys = ["true".to_string(), "false".to_string()];
            let (p_true, p_false) = resolve_noul_p_true(&default_keys, &probs);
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
        PreparedQuestionMeta::Eg2Noul {
            option_keys,
            input_tokens,
            truncated,
            dropped_state_tokens,
        } => format_eg2_noul_answer(
            option_keys,
            logits_slice.first().context("missing noul logits")?,
            *input_tokens,
            *truncated,
            *dropped_state_tokens,
            strict,
        ),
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

    #[test]
    fn test_eg2_prompt_renderer_noul_r1_polarity_and_spans() {
        let renderer = Eg2PromptRenderer::default();
        let state = Value::String("Telemetry check on <image> and <audio>".to_string());
        let rendered = renderer.render_noul(
            Some(&state),
            Some(&Value::String("Is the unit healthy?".to_string())),
            Some(&Value::String("Unit passed all probes.".to_string())),
            Some(&Value::String("Unit failed a probe.".to_string())),
            1,
            1,
        );

        assert_eq!(rendered.opt_keys, vec!["false".to_string(), "true".to_string()]);
        assert!(rendered.full_prompt.contains("<|image|>"));
        assert!(rendered.full_prompt.contains("<|audio|>"));
        assert!(rendered.full_prompt.contains("\nQuestion: Is the unit healthy?\nOptions:\n- false: Unit failed a probe.\n- true: Unit passed all probes."));
        assert_eq!(
            &rendered.suffix[rendered.q_char_span.0..rendered.q_char_span.1],
            "Is the unit healthy?"
        );
        assert_eq!(
            &rendered.suffix[rendered.opt_char_spans[0].0..rendered.opt_char_spans[0].1],
            "Unit failed a probe."
        );
        assert_eq!(
            &rendered.suffix[rendered.opt_char_spans[1].0..rendered.opt_char_spans[1].1],
            "Unit passed all probes."
        );

        // R1 Polarity check: EG2 outputs [false, true], so logits=[0.0, 2.0] means p_true > 0.88.
        let ans = format_eg2_noul_answer(
            &rendered.opt_keys,
            &[0.0_f32, 2.0_f32],
            64,
            false,
            0,
            false,
        )
        .unwrap();
        let p_true = ans["noul"].as_f64().unwrap();
        assert!(p_true > 0.88, "expected p_true > 0.88, got {p_true}");
        assert_eq!(ans["value"], Value::Bool(true));

        // Direct key-based lookup stays invariant under ["true", "false"] vs ["false", "true"].
        let (pt_eg2, pf_eg2) =
            resolve_noul_p_true(&["false".into(), "true".into()], &[0.15, 0.85]);
        let (pt_leg, pf_leg) =
            resolve_noul_p_true(&["true".into(), "false".into()], &[0.85, 0.15]);
        assert!((pt_eg2 - 0.85).abs() < 1e-9);
        assert!((pf_eg2 - 0.15).abs() < 1e-9);
        assert!((pt_leg - 0.85).abs() < 1e-9);
        assert!((pf_leg - 0.15).abs() < 1e-9);
    }

    #[test]
    fn test_eg2_prompt_renderer_no_prefix_strip_and_offset_mapping() {
        let renderer = Eg2PromptRenderer::default();
        let mut opts = IndexMap::new();
        opts.insert("b".into(), Value::String("Beta".into()));
        opts.insert("a".into(), Value::String("Alpha".into()));
        let rendered = renderer.render_prompt(None, "Pick one", &opts, "choice", 0, 0);
        assert_eq!(rendered.opt_keys, vec!["a".to_string(), "b".to_string()]);
        assert!(rendered.full_prompt.starts_with("Question: Pick one"));
        assert_eq!(
            &rendered.full_prompt[rendered.q_char_span.0..rendered.q_char_span.1],
            "Pick one"
        );
        assert_eq!(
            &rendered.full_prompt[rendered.opt_char_spans[0].0..rendered.opt_char_spans[0].1],
            "Alpha"
        );
        assert_eq!(
            &rendered.full_prompt[rendered.opt_char_spans[1].0..rendered.opt_char_spans[1].1],
            "Beta"
        );

        // Simulated tokenized suffix with an extra BOS prefix token at offset (0, 0) + media span shift.
        let q_bytes = &rendered.suffix;
        let q_start = rendered.q_char_span.0 + 10;
        let o0_start = rendered.opt_char_spans[0].0 + 10;
        let offsets = vec![
            (0usize, 0usize),
            (0, 10),
            (q_start, rendered.q_char_span.1 + 10),
            (o0_start, rendered.opt_char_spans[0].1 + 10),
            (rendered.opt_char_spans[1].0 + 10, rendered.opt_char_spans[1].1 + 10),
        ];
        let (q_tok, o_toks) = Eg2PromptRenderer::map_suffix_spans_from_offsets(
            &offsets,
            offsets.len(),
            q_bytes.len(),
            rendered.q_char_span,
            &rendered.opt_char_spans,
        );
        assert_eq!(q_tok, (2, 3));
        assert_eq!(o_toks, vec![(3, 4), (4, 5)]);
    }

    #[test]
    fn test_multi_question_shared_state_prompt_rendering_and_span_isolation() {
        let renderer = Eg2PromptRenderer::default();
        let shared_state = serde_json::json!({
            "ticket": "Order #404 on <image> with <audio> clip",
            "status": "open"
        });

        // 1. Explicit criteria polarity invariance: {"true": t, "false": f} vs {"false": f, "true": t}
        //    must render byte-identical prompt, suffix, q_char_span, opt_char_spans, and opt_keys.
        let mut noul_tf = IndexMap::new();
        noul_tf.insert("true".into(), Value::String("Ticket is valid.".into()));
        noul_tf.insert("false".into(), Value::String("Ticket is invalid.".into()));

        let mut noul_ft = IndexMap::new();
        noul_ft.insert("false".into(), Value::String("Ticket is invalid.".into()));
        noul_ft.insert("true".into(), Value::String("Ticket is valid.".into()));

        let r_tf = renderer.render_prompt(Some(&shared_state), "Is ticket valid?", &noul_tf, "noul", 1, 1);
        let r_ft = renderer.render_prompt(Some(&shared_state), "Is ticket valid?", &noul_ft, "noul", 1, 1);
        assert_eq!(r_tf, r_ft);
        assert_eq!(r_tf.opt_keys, vec!["false".to_string(), "true".to_string()]);
        assert_eq!(&r_tf.suffix[r_tf.opt_char_spans[0].0..r_tf.opt_char_spans[0].1], "Ticket is invalid.");
        assert_eq!(&r_tf.suffix[r_tf.opt_char_spans[1].0..r_tf.opt_char_spans[1].1], "Ticket is valid.");

        // Verify noul answer polarity resolves strictly by key regardless of caller order.
        let ans_tf = format_eg2_noul_answer(&r_tf.opt_keys, &[0.2_f32, 1.8_f32], 32, false, 0, false).unwrap();
        let ans_ft = format_eg2_noul_answer(&r_ft.opt_keys, &[0.2_f32, 1.8_f32], 32, false, 0, false).unwrap();
        assert!((ans_tf["noul"].as_f64().unwrap() - ans_ft["noul"].as_f64().unwrap()).abs() < 1e-12);
        assert!(ans_tf["noul"].as_f64().unwrap() > 0.8);

        // 2. Multi-question & SideQuestions shared-state prefix + isolated suffix span invariant:
        //    Adding or reordering sibling questions must never alter any rendered prefix, suffix, or char span.
        let mut choice_opts = IndexMap::new();
        choice_opts.insert("billing".into(), Value::String("Billing issue".into()));
        choice_opts.insert("auth".into(), Value::String("Auth issue".into()));

        let mut score_opts = IndexMap::new();
        score_opts.insert("0".into(), Value::String("Low".into()));
        score_opts.insert("1".into(), Value::String("High".into()));

        let mut side_q1 = IndexMap::new();
        side_q1.insert("true".into(), Value::String("Mentions refund".into()));
        side_q1.insert("false".into(), Value::String("No refund".into()));

        let mut side_q2 = IndexMap::new();
        side_q2.insert("true".into(), Value::String("Contains attachment".into()));
        side_q2.insert("false".into(), Value::String("No attachment".into()));

        let base_set = [
            ("q_noul", "Is ticket valid?", &noul_tf, "noul"),
            ("q_choice", "Which team?", &choice_opts, "choice"),
            ("q_score", "Severity?", &score_opts, "score"),
        ];
        let augmented_reordered_set = [
            ("sq_2", "Attachment present?", &side_q2, "noul"),
            ("q_score", "Severity?", &score_opts, "score"),
            ("sq_1", "Refund requested?", &side_q1, "noul"),
            ("q_noul", "Is ticket valid?", &noul_tf, "noul"),
            ("q_choice", "Which team?", &choice_opts, "choice"),
        ];

        let render_set = |items: &[(&str, &str, &IndexMap<String, Value>, &str)]| {
            items
                .iter()
                .map(|&(id, q, opts, kind)| {
                    (
                        id.to_string(),
                        renderer.render_prompt(Some(&shared_state), q, opts, kind, 1, 1),
                    )
                })
                .collect::<IndexMap<String, Eg2RenderedPrompt>>()
        };

        let m_base = render_set(&base_set);
        let m_aug = render_set(&augmented_reordered_set);

        let expected_prefix_len = m_base["q_noul"].full_prompt.len() - m_base["q_noul"].suffix.len();
        let expected_prefix = &m_base["q_noul"].full_prompt[..expected_prefix_len];
        for (qid, rendered) in m_base.iter().chain(m_aug.iter()) {
            let p_len = rendered.full_prompt.len() - rendered.suffix.len();
            assert_eq!(
                &rendered.full_prompt[..p_len],
                expected_prefix,
                "shared prefix drifted for {qid}"
            );
            assert!(
                rendered.q_char_span.1 <= rendered.opt_char_spans[0].0,
                "question span must precede option spans for {qid}"
            );
            for w in rendered.opt_char_spans.windows(2) {
                assert!(w[0].1 <= w[1].0, "option spans overlapped for {qid}");
            }
        }
        for qid in ["q_noul", "q_choice", "q_score"] {
            assert_eq!(
                m_base[qid], m_aug[qid],
                "adding/reordering sibling/side questions mutated {qid}"
            );
        }

        // 3. Media expansion preserves exact isolated spans per question independently.
        let exp_base = renderer.expand_with_media(
            &m_base["q_choice"],
            &[3],
            &[2],
            "<|image>",
            "<image|>",
            "<|audio>",
            "<audio|>",
        );
        let exp_aug = renderer.expand_with_media(
            &m_aug["q_choice"],
            &[3],
            &[2],
            "<|image>",
            "<image|>",
            "<|audio>",
            "<audio|>",
        );
        assert_eq!(exp_base, exp_aug);
        assert_eq!(&exp_base.suffix[exp_base.q_char_span.0..exp_base.q_char_span.1], "Which team?");
        assert_eq!(&exp_base.suffix[exp_base.opt_char_spans[0].0..exp_base.opt_char_spans[0].1], "Auth issue");
        assert_eq!(&exp_base.suffix[exp_base.opt_char_spans[1].0..exp_base.opt_char_spans[1].1], "Billing issue");
    }
}
