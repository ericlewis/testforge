//! Herb-Omni v3 ("No-Bridge" Early-Fusion) Candle serving primitives.
//!
//! Matches `src/testforge/modeling/herb_omni_v3.py`,
//! `src/testforge/modeling/ultravbert_warmstart.py`, and
//! `docs/HERB_OMNI_V3_NO_BRIDGE_SPEC.md`:
//! - `EarlyInlineMediaConfig` + `FusionMode` (`"bridge"` default for v2.1/v2.2 compat)
//! - `splice_inline_media_embeds` + `InlineMediaSpan` (`(start, end, content_start, content_end, hp, wp, hg, wg)`)
//! - `build_shared_state_block_diag_mask` + `build_shared_state_position_ids` +
//!   `select_serving_attention_path` with `#175` `FullBidirectionalBox` guard
//! - `SpatialBoxHeadV3` bridge-free 2-level UNet/FPN localization head
//! - `permute_chw_patch_embed_to_hwc` for `UltraVBERT` `patch_embedding.weight` (`#202` Part A)

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{ops, Linear, Module, VarBuilder};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::model::nn_ops::{
    interpolate_bilinear_2d_chw, linear, linear_no_bias, GroupNorm, LayerNorm, LnLinear,
};

pub const DEFAULT_IMAGE_TOKENS: usize = 64;
pub const HIGHRES_BOX_TOKENS: usize = 144;
pub const SHARED_STATE_DENSE_SDPA_MAX_LEN: usize = 1024;

/// Fusion mode (`"bridge"` for legacy v2.1/v2.2, `"early_inline"` for Omni v3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FusionMode {
    #[default]
    Bridge,
    EarlyInline,
}

/// Candle serving execution path (`#136` Pin 4 + `#175` FullBidirectionalBox guard).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingAttentionPath {
    /// `noul`/`choice`/`score` with `total_len <= shared_state_sdpa_max_len` (default `1024`).
    DenseSdpaPacked,
    /// `noul`/`choice`/`score` with `total_len > shared_state_sdpa_max_len`.
    MediaCacheVarlen,
    /// `type: "box"` — ALWAYS executes under full-bidirectional attention so target-scene
    /// visual tokens attend directly to the box query and reference exemplars (`#175`).
    FullBidirectionalBox,
}

/// Backward-compatible `config.json` subset for Herb-Omni v3 early-inline serving.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarlyInlineMediaConfig {
    #[serde(default)]
    pub fusion_mode: FusionMode,
    #[serde(default = "default_image_tokens")]
    pub default_image_tokens: usize,
    #[serde(default = "default_highres_box_tokens")]
    pub highres_box_tokens: usize,
    #[serde(default = "default_shared_state_sdpa_max_len")]
    pub shared_state_sdpa_max_len: usize,
    #[serde(alias = "pooling_kernel_size", default = "default_pixel_shuffle_factor")]
    pub vision_pixel_shuffle_factor: usize,
    #[serde(default)]
    pub has_vision_fusion: bool,
    #[serde(default)]
    pub has_audio_fusion: bool,
    #[serde(default = "default_box_head_version")]
    pub box_head_version: usize,
    #[serde(default = "default_box_head_dim")]
    pub box_head_dim: usize,
}

fn default_image_tokens() -> usize {
    DEFAULT_IMAGE_TOKENS
}
fn default_highres_box_tokens() -> usize {
    HIGHRES_BOX_TOKENS
}
fn default_shared_state_sdpa_max_len() -> usize {
    SHARED_STATE_DENSE_SDPA_MAX_LEN
}
fn default_pixel_shuffle_factor() -> usize {
    2
}
fn default_box_head_version() -> usize {
    3
}
fn default_box_head_dim() -> usize {
    256
}

impl Default for EarlyInlineMediaConfig {
    fn default() -> Self {
        Self {
            fusion_mode: FusionMode::EarlyInline,
            default_image_tokens: DEFAULT_IMAGE_TOKENS,
            highres_box_tokens: HIGHRES_BOX_TOKENS,
            shared_state_sdpa_max_len: SHARED_STATE_DENSE_SDPA_MAX_LEN,
            vision_pixel_shuffle_factor: 2,
            has_vision_fusion: false,
            has_audio_fusion: false,
            box_head_version: 3,
            box_head_dim: 256,
        }
    }
}

impl EarlyInlineMediaConfig {
    pub fn validate(&self) -> Result<()> {
        if self.fusion_mode == FusionMode::EarlyInline
            && (self.has_vision_fusion || self.has_audio_fusion)
        {
            bail!(
                "Herb-Omni v3 early_inline mode forbids cross-attention bridges \
                 (has_vision_fusion={}, has_audio_fusion={})",
                self.has_vision_fusion,
                self.has_audio_fusion
            );
        }
        if self.vision_pixel_shuffle_factor == 0 {
            bail!("vision_pixel_shuffle_factor must be > 0");
        }
        Ok(())
    }

    pub fn max_raw_patches_for_mode(&self, high_res: bool) -> usize {
        let tok = if high_res {
            self.highres_box_tokens
        } else {
            self.default_image_tokens
        };
        tok * self.vision_pixel_shuffle_factor * self.vision_pixel_shuffle_factor
    }

    /// Spatial pooling kernel factor (`k=2` for Omni v3 PixelShuffle, `k=3` for Gemma4/EG2).
    pub fn pooling_kernel_size(&self) -> usize {
        self.vision_pixel_shuffle_factor
    }

    pub fn for_eg2(pooling_kernel_size: usize) -> Self {
        Self {
            fusion_mode: FusionMode::EarlyInline,
            default_image_tokens: 280,
            highres_box_tokens: 280,
            shared_state_sdpa_max_len: SHARED_STATE_DENSE_SDPA_MAX_LEN,
            vision_pixel_shuffle_factor: pooling_kernel_size.max(1),
            has_vision_fusion: false,
            has_audio_fusion: false,
            box_head_version: 3,
            box_head_dim: 256,
        }
    }

    pub fn select_attention_path(
        &self,
        total_len: usize,
        question_type: Option<&str>,
    ) -> ServingAttentionPath {
        select_serving_attention_path(total_len, self.shared_state_sdpa_max_len, question_type)
    }
}

/// High-resolution pre-pool (`hp x wp`) and contextualized pooled (`hg x wg`) grid geometry
/// parameterized by `pooling_kernel_size` (`k=2` for Omni v3 vs `k=3` for EG2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialBoxGridShape {
    pub hp: usize,
    pub wp: usize,
    pub hg: usize,
    pub wg: usize,
    pub pooling_kernel_size: usize,
}

impl SpatialBoxGridShape {
    pub fn raw_patch_count(&self) -> usize {
        self.hp * self.wp
    }

    pub fn pooled_token_count(&self) -> usize {
        self.hg * self.wg
    }

    pub fn validate_contextual_len(&self, key: &str, actual: usize) -> Result<()> {
        let expected = self.pooled_token_count();
        if actual != expected {
            bail!(
                "Spliced target span {key:?} has {actual} tokens, expected hg*wg={expected} (hp={}, wp={}, k={})",
                self.hp,
                self.wp,
                self.pooling_kernel_size
            );
        }
        Ok(())
    }
}

/// Compute pooled `(hg, wg)` spatial grid dimensions from patch counts `(hp, wp)` and kernel size `k`.
pub fn compute_spatial_box_grid(
    hp: usize,
    wp: usize,
    pooling_kernel_size: usize,
) -> Result<SpatialBoxGridShape> {
    if hp == 0 || wp == 0 {
        bail!("Spatial box grid requires hp > 0 and wp > 0, got ({hp}, {wp})");
    }
    if pooling_kernel_size == 0 {
        bail!("pooling_kernel_size must be > 0");
    }
    let hg = (hp / pooling_kernel_size).max(1);
    let wg = (wp / pooling_kernel_size).max(1);
    Ok(SpatialBoxGridShape {
        hp,
        wp,
        hg,
        wg,
        pooling_kernel_size,
    })
}

/// Extract `(hp, wp, hg, wg)` from Gemma4/NaFlex 2D `(x, y)` patch coordinates, ignoring `(-1, -1)` pads.
pub fn extract_spatial_box_grid_from_coords(
    coords: &[(i64, i64)],
    pooling_kernel_size: usize,
) -> Result<SpatialBoxGridShape> {
    if pooling_kernel_size == 0 {
        bail!("pooling_kernel_size must be > 0");
    }
    let mut max_x: Option<i64> = None;
    let mut max_y: Option<i64> = None;
    for &(x, y) in coords {
        if x < 0 || y < 0 {
            continue;
        }
        max_x = Some(max_x.map_or(x, |m| m.max(x)));
        max_y = Some(max_y.map_or(y, |m| m.max(y)));
    }
    let wp = (max_x.context("Image has zero valid patch coordinates")? + 1) as usize;
    let hp = (max_y.context("Image has zero valid patch coordinates")? + 1) as usize;
    compute_spatial_box_grid(hp, wp, pooling_kernel_size)
}

/// Select Candle serving attention path (`#136` Pin 4 + `#175` FullBidirectionalBox guard).
///
/// `type: "box"` NEVER runs under the prefix-isolated shared-state packed mask because
/// `SpatialBoxHeadV3` reads contextualized target-scene patches from the prefix.
pub fn select_serving_attention_path(
    total_len: usize,
    dense_sdpa_max_len: usize,
    question_type: Option<&str>,
) -> ServingAttentionPath {
    if let Some(qt) = question_type {
        if qt.trim().eq_ignore_ascii_case("box") {
            return ServingAttentionPath::FullBidirectionalBox;
        }
    }
    if total_len <= dense_sdpa_max_len {
        ServingAttentionPath::DenseSdpaPacked
    } else {
        ServingAttentionPath::MediaCacheVarlen
    }
}

// ---------------------------------------------------------------------------
// Inline <asset> Span Splicing into UltraBERT inputs_embeds (#136 Pin 2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaModality {
    Image,
    Audio,
}

/// Half-open `[start, end)` token span of an `<asset_key>` placeholder in text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceholderSpan {
    pub key: String,
    pub start: usize,
    pub end: usize,
}

impl PlaceholderSpan {
    pub fn new(key: impl Into<String>, start: usize, end: usize) -> Result<Self> {
        let key = key.into();
        if end < start {
            bail!("Invalid placeholder span [{start}, {end}) for key={key:?}");
        }
        Ok(Self { key, start, end })
    }
}

/// Boundary-wrapped projected media tensor ready for inline `inputs_embeds` splicing.
#[derive(Debug, Clone)]
pub struct MediaSpan {
    pub key: String,
    pub modality: MediaModality,
    pub embeds: Tensor, // [L_m, H]
    pub has_boundary_tokens: bool,
    pub hp: usize,
    pub wp: usize,
    pub hg: usize,
    pub wg: usize,
    pub num_frames: usize,
}

impl MediaSpan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: impl Into<String>,
        modality: MediaModality,
        embeds: Tensor,
        has_boundary_tokens: bool,
        hp: usize,
        wp: usize,
        hg: usize,
        wg: usize,
    ) -> Result<Self> {
        let key = key.into();
        let (l_m, _h) = embeds
            .dims2()
            .with_context(|| format!("MediaSpan {key:?} embeds must be 2D [L_m, H]"))?;
        let boundary = if has_boundary_tokens { 2 } else { 0 };
        if l_m < boundary {
            bail!("MediaSpan {key:?} has has_boundary_tokens=true but length={l_m} < 2");
        }
        let content_len = l_m - boundary;
        if modality == MediaModality::Image && (hg > 0 || wg > 0) && content_len != hg * wg {
            bail!(
                "Image MediaSpan {key:?} content_len={content_len} != hg*wg ({hg}*{wg})"
            );
        }
        let num_frames = if modality == MediaModality::Audio {
            content_len
        } else {
            0
        };
        Ok(Self {
            key,
            modality,
            embeds,
            has_boundary_tokens,
            hp,
            wp,
            hg,
            wg,
            num_frames,
        })
    }
}

/// Wrap `[N, H]` projected patches/frames with `[<start>, content, <end>]` boundary vectors.
#[allow(clippy::too_many_arguments)]
pub fn wrap_media_span(
    key: impl Into<String>,
    modality: MediaModality,
    content_embeds: &Tensor,
    start_embed: &Tensor,
    end_embed: &Tensor,
    hp: usize,
    wp: usize,
    hg: usize,
    wg: usize,
) -> Result<MediaSpan> {
    let (_n, h) = content_embeds
        .dims2()
        .context("wrap_media_span content_embeds must be 2D [N, H]")?;
    let s_tok = start_embed
        .reshape((1, h))?
        .to_device(content_embeds.device())?
        .to_dtype(content_embeds.dtype())?;
    let e_tok = end_embed
        .reshape((1, h))?
        .to_device(content_embeds.device())?
        .to_dtype(content_embeds.dtype())?;
    let wrapped = Tensor::cat(&[&s_tok, content_embeds, &e_tok], 0)?;
    MediaSpan::new(key, modality, wrapped, true, hp, wp, hg, wg)
}

/// Exact post-splice coordinates of an inline or fallback media span inside `inputs_embeds`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineMediaSpan {
    pub key: String,
    pub modality: MediaModality,
    pub start: usize,
    pub end: usize,
    pub content_start: usize,
    pub content_end: usize,
    pub hp: usize,
    pub wp: usize,
    pub hg: usize,
    pub wg: usize,
    pub was_inline: bool,
}

impl InlineMediaSpan {
    pub fn num_content_tokens(&self) -> usize {
        self.content_end.saturating_sub(self.content_start)
    }
}

/// Result of `splice_inline_media_embeds` with full coordinate tracking and span remapping.
#[derive(Debug, Clone)]
pub struct SplicedSequence {
    pub inputs_embeds: Tensor,
    pub media_coords: Vec<InlineMediaSpan>,
    pub inline_spans_candle: Vec<(usize, Tensor)>,
    pub orig_text_len: usize,
    text_segments: Vec<(usize, usize, usize)>,
}

impl SplicedSequence {
    pub fn seq_len(&self) -> Result<usize> {
        let dims = self.inputs_embeds.dims();
        if dims.len() < 2 {
            bail!("SplicedSequence.inputs_embeds must be >= 2D");
        }
        Ok(dims[dims.len() - 2])
    }

    pub fn coord_for(&self, key: &str, occurrence: usize) -> Result<&InlineMediaSpan> {
        self.media_coords
            .iter()
            .filter(|c| c.key == key)
            .nth(occurrence)
            .with_context(|| format!("No spliced media span for key={key:?} occurrence={occurrence}"))
    }

    pub fn remap_pos(&self, orig_pos: usize, side_right: bool) -> Result<usize> {
        if orig_pos > self.orig_text_len {
            bail!("orig_pos={orig_pos} outside [0, {}]", self.orig_text_len);
        }
        for &(orig_s, orig_e, new_s) in &self.text_segments {
            if orig_s <= orig_pos && orig_pos <= orig_e {
                if (orig_pos == orig_e && side_right) || orig_pos < orig_e || !side_right {
                    return Ok(new_s + (orig_pos - orig_s));
                }
            }
        }
        let mut prev_end = 0usize;
        for &(orig_s, orig_e, new_s) in &self.text_segments {
            if orig_pos < orig_s {
                return Ok(if side_right { new_s } else { prev_end });
            }
            prev_end = new_s + (orig_e - orig_s);
        }
        self.seq_len()
    }

    pub fn remap_span(&self, orig_start: usize, orig_end: usize) -> Result<(usize, usize)> {
        Ok((
            self.remap_pos(orig_start, false)?,
            self.remap_pos(orig_end, true)?,
        ))
    }
}

/// Splice boundary-wrapped `MediaSpan`s into `text_embeds` (`[L, H]` or `[1, L, H]`)
/// at `<asset>` placeholder spans, with prefix fallback for unreferenced media at `prefix_insert_pos`.
pub fn splice_inline_media_embeds(
    text_embeds: &Tensor,
    placeholder_spans: &[PlaceholderSpan],
    media_spans: &[MediaSpan],
    prefix_insert_pos: usize,
) -> Result<SplicedSequence> {
    let squeeze_batch = match text_embeds.rank() {
        2 => false,
        3 => {
            if text_embeds.dim(0)? != 1 {
                bail!("splice_inline_media_embeds expects [L, H] or [1, L, H]");
            }
            true
        }
        r => bail!("splice_inline_media_embeds expects 2D or 3D tensor, got {r}D"),
    };
    let base = if squeeze_batch {
        text_embeds.i(0)?
    } else {
        text_embeds.clone()
    };
    let (orig_len, hidden_size) = base.dims2()?;
    if prefix_insert_pos > orig_len {
        bail!("prefix_insert_pos={prefix_insert_pos} > orig_len={orig_len}");
    }

    let mut media_by_key: HashMap<&str, &MediaSpan> = HashMap::with_capacity(media_spans.len());
    for m in media_spans {
        if m.embeds.dim(1)? != hidden_size {
            bail!(
                "MediaSpan {:?} hidden_size={} != text_embeds hidden_size={hidden_size}",
                m.key,
                m.embeds.dim(1)?
            );
        }
        media_by_key.insert(m.key.as_str(), m);
    }

    let mut sorted_ph: Vec<&PlaceholderSpan> = placeholder_spans.iter().collect();
    sorted_ph.sort_by_key(|sp| (sp.start, sp.end));

    let mut prev_end = 0usize;
    let mut active_ph: Vec<&PlaceholderSpan> = Vec::new();
    let mut referenced_keys: HashSet<&str> = HashSet::new();
    for sp in sorted_ph {
        if sp.end > orig_len {
            bail!("Placeholder {:?} [{}, {}) exceeds orig_len={orig_len}", sp.key, sp.start, sp.end);
        }
        if sp.start < prev_end {
            bail!("Overlapping placeholder span {:?} near {prev_end}", sp.key);
        }
        prev_end = sp.end;
        if media_by_key.contains_key(sp.key.as_str()) {
            referenced_keys.insert(sp.key.as_str());
            active_ph.push(sp);
        }
    }

    let fallback_spans: Vec<&MediaSpan> = media_spans
        .iter()
        .filter(|m| !referenced_keys.contains(m.key.as_str()))
        .collect();

    if !fallback_spans.is_empty() {
        for sp in &active_ph {
            if sp.start < prefix_insert_pos && prefix_insert_pos < sp.end {
                bail!("prefix_insert_pos={prefix_insert_pos} falls inside placeholder {:?}", sp.key);
            }
        }
    }

    let mut chunks: Vec<Tensor> = Vec::new();
    let mut coords: Vec<InlineMediaSpan> = Vec::new();
    let mut candle_spans: Vec<(usize, Tensor)> = Vec::new();
    let mut text_segments: Vec<(usize, usize, usize)> = Vec::new();

    let mut cursor_text = 0usize;
    let mut cursor_out = 0usize;
    let mut fallback_inserted = false;

    let emit_text = |t_start: usize,
                     t_end: usize,
                     chunks: &mut Vec<Tensor>,
                     segs: &mut Vec<(usize, usize, usize)>,
                     c_out: &mut usize|
     -> Result<()> {
        if t_end > t_start {
            chunks.push(base.narrow(0, t_start, t_end - t_start)?);
            segs.push((t_start, t_end, *c_out));
            *c_out += t_end - t_start;
        }
        Ok(())
    };

    let emit_media = |m: &MediaSpan,
                      was_inline: bool,
                      chunks: &mut Vec<Tensor>,
                      coords: &mut Vec<InlineMediaSpan>,
                      c_spans: &mut Vec<(usize, Tensor)>,
                      c_out: &mut usize|
     -> Result<()> {
        let emb = m
            .embeds
            .to_device(base.device())?
            .to_dtype(base.dtype())?;
        let m_len = emb.dim(0)?;
        let m_start = *c_out;
        let m_end = m_start + m_len;
        let (c_start, c_end) = if m.has_boundary_tokens {
            (m_start + 1, m_end - 1)
        } else {
            (m_start, m_end)
        };
        chunks.push(emb.clone());
        coords.push(InlineMediaSpan {
            key: m.key.clone(),
            modality: m.modality,
            start: m_start,
            end: m_end,
            content_start: c_start,
            content_end: c_end,
            hp: m.hp,
            wp: m.wp,
            hg: m.hg,
            wg: m.wg,
            was_inline,
        });
        c_spans.push((m_start, emb));
        *c_out = m_end;
        Ok(())
    };

    for sp in active_ph {
        if !fallback_inserted && !fallback_spans.is_empty() && prefix_insert_pos <= sp.start {
            emit_text(cursor_text, prefix_insert_pos, &mut chunks, &mut text_segments, &mut cursor_out)?;
            cursor_text = prefix_insert_pos;
            for m in &fallback_spans {
                emit_media(m, false, &mut chunks, &mut coords, &mut candle_spans, &mut cursor_out)?;
            }
            fallback_inserted = true;
        }
        emit_text(cursor_text, sp.start, &mut chunks, &mut text_segments, &mut cursor_out)?;
        let m = media_by_key[sp.key.as_str()];
        emit_media(m, true, &mut chunks, &mut coords, &mut candle_spans, &mut cursor_out)?;
        cursor_text = sp.end;
    }

    if !fallback_inserted && !fallback_spans.is_empty() && prefix_insert_pos <= orig_len {
        emit_text(cursor_text, prefix_insert_pos, &mut chunks, &mut text_segments, &mut cursor_out)?;
        cursor_text = prefix_insert_pos;
        for m in &fallback_spans {
            emit_media(m, false, &mut chunks, &mut coords, &mut candle_spans, &mut cursor_out)?;
        }
    }
    emit_text(cursor_text, orig_len, &mut chunks, &mut text_segments, &mut cursor_out)?;

    let out_embeds = if chunks.is_empty() {
        Tensor::zeros((0, hidden_size), base.dtype(), base.device())?
    } else {
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 0)?
    };
    let out_embeds = if squeeze_batch {
        out_embeds.unsqueeze(0)?
    } else {
        out_embeds
    };

    Ok(SplicedSequence {
        inputs_embeds: out_embeds,
        media_coords: coords,
        inline_spans_candle: candle_spans,
        orig_text_len: orig_len,
        text_segments,
    })
}

// ---------------------------------------------------------------------------
// Shared-State Block-Diagonal Mask & Position IDs (#136 Pin 4, #175)
// ---------------------------------------------------------------------------

/// Build `[1, 1, total_len, total_len]` FP32 additive attention mask (`0.0` = attend, `-1e9` = mask).
///
/// Invariants:
/// - Prefix `[0..prefix_len)` attends bidirectionally to `[0..prefix_len)` ONLY.
/// - Each `q_k` attends to `[0..prefix_len)` + itself, with zero cross-question attention.
pub fn build_shared_state_block_diag_mask(
    prefix_len: usize,
    q_lens: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let total_len: usize = prefix_len + q_lens.iter().sum::<usize>();
    let mut data = vec![-1e9_f32; total_len * total_len];

    // 1. Prefix -> Prefix
    for r in 0..prefix_len {
        let row = r * total_len;
        for c in 0..prefix_len {
            data[row + c] = 0.0;
        }
    }

    // 2. Each question q_k -> Prefix + self
    let mut cursor = prefix_len;
    for &ql in q_lens {
        let end = cursor + ql;
        for r in cursor..end {
            let row = r * total_len;
            for c in 0..prefix_len {
                data[row + c] = 0.0;
            }
            for c in cursor..end {
                data[row + c] = 0.0;
            }
        }
        cursor = end;
    }

    Ok(Tensor::from_vec(data, (1, 1, total_len, total_len), device)?)
}

/// Checked variant enforcing `#175` `FullBidirectionalBox` guard and `<= max_len` dense SDPA cap.
pub fn build_shared_state_block_diag_mask_checked(
    prefix_len: usize,
    q_lens: &[usize],
    question_types: Option<&[&str]>,
    max_len: usize,
    device: &Device,
) -> Result<Tensor> {
    if let Some(qts) = question_types {
        for &qt in qts {
            if select_serving_attention_path(0, max_len, Some(qt))
                == ServingAttentionPath::FullBidirectionalBox
            {
                bail!(
                    "#175 guard violation: type=\"box\" must NEVER run inside prefix-isolated \
                     shared-state block-diagonal mask; dispatch via FullBidirectionalBox."
                );
            }
        }
    }
    let total_len: usize = prefix_len + q_lens.iter().sum::<usize>();
    if total_len > max_len {
        bail!(
            "Shared-state dense SDPA mask total_len={total_len} exceeds max_len={max_len}; \
             use MediaCacheVarlen fallback."
        );
    }
    build_shared_state_block_diag_mask(prefix_len, q_lens, device)
}

/// Build shared logical RoPE position IDs `[total_len]` (`U32`) for packed multi-question passes.
///
/// Prefix gets `0..prefix_len`; every sibling `q_k` starts at `prefix_len..prefix_len + q_k`.
pub fn build_shared_state_position_ids(
    prefix_len: usize,
    q_lens: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let total_len: usize = prefix_len + q_lens.iter().sum::<usize>();
    let mut pos = Vec::with_capacity(total_len);
    for p in 0..prefix_len {
        pos.push(p as u32);
    }
    for &ql in q_lens {
        for q in 0..ql {
            pos.push((prefix_len + q) as u32);
        }
    }
    Ok(Tensor::from_vec(pos, total_len, device)?)
}

// ---------------------------------------------------------------------------
// UltraVBERT CHW -> HWC Patch Embedding Permute (#202 Part A)
// ---------------------------------------------------------------------------

/// Permute PyTorch `Conv2d` CHW `patch_embedding.weight` `[out_dim, C, ph, pw]`
/// into Candle's `[out_dim, ph * pw * C]` HWC patchify layout (`media.rs:181`).
///
/// Direct `.reshape((out_dim, ph * pw * C))` scrambles RGB channels!
pub fn permute_chw_patch_embed_to_hwc(weight: &Tensor) -> Result<Tensor> {
    let (out_dim, c, ph, pw) = weight
        .dims4()
        .context("patch_embedding.weight must be 4D [out_dim, C, ph, pw]")?;
    Ok(weight
        .permute((0, 2, 3, 1))?
        .reshape((out_dim, ph * pw * c))?
        .contiguous()?)
}

// ---------------------------------------------------------------------------
// Bridge-Free SpatialBoxHeadV3
// ---------------------------------------------------------------------------

fn choose_gn_groups(channels: usize, max_groups: usize) -> usize {
    for g in (1..=max_groups.min(channels)).rev() {
        if channels % g == 0 {
            return g;
        }
    }
    1
}

struct SepConv2dBlockV3 {
    dw_w: Tensor,
    dw_b: Tensor,
    gn: GroupNorm,
    pw1_w: Tensor,
    pw1_b: Tensor,
    pw2_w: Tensor,
    pw2_b: Tensor,
    dim: usize,
    dilation: usize,
}

impl SepConv2dBlockV3 {
    fn load(dim: usize, dilation: usize, vb: VarBuilder) -> Result<Self> {
        let dw_w = vb.get((dim, 1, 3, 3), "dw.weight")?.to_dtype(DType::F32)?;
        let dw_b = vb
            .get(dim, "dw.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, dim, 1, 1))?;
        let gn = GroupNorm::load(choose_gn_groups(dim, 8), dim, 1e-5, vb.pp("gn"))?;
        let pw1_w = vb.get((dim * 2, dim, 1, 1), "pw1.weight")?.to_dtype(DType::F32)?;
        let pw1_b = vb
            .get(dim * 2, "pw1.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, dim * 2, 1, 1))?;
        let pw2_w = vb.get((dim, dim * 2, 1, 1), "pw2.weight")?.to_dtype(DType::F32)?;
        let pw2_b = vb
            .get(dim, "pw2.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, dim, 1, 1))?;
        Ok(Self {
            dw_w,
            dw_b,
            gn,
            pw1_w,
            pw1_b,
            pw2_w,
            pw2_b,
            dim,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = x
            .conv2d(&self.dw_w, self.dilation, 1, self.dilation, self.dim)?
            .broadcast_add(&self.dw_b)?;
        let h = self.gn.forward(&h)?;
        let h = h
            .conv2d(&self.pw1_w, 0, 1, 1, 1)?
            .broadcast_add(&self.pw1_b)?
            .gelu_erf()?;
        let h = h
            .conv2d(&self.pw2_w, 0, 1, 1, 1)?
            .broadcast_add(&self.pw2_b)?;
        Ok((x + h)?)
    }
}

struct Mlp2 {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp2 {
    fn load(in_dim: usize, hidden_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: linear(in_dim, hidden_dim, vb.pp("0"))?,
            fc2: linear(hidden_dim, out_dim, vb.pp("2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.fc2.forward(&self.fc1.forward(x)?.gelu_erf()?)?)
    }
}

struct LnMlp2 {
    ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl LnMlp2 {
    fn load(in_dim: usize, hidden_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln: LayerNorm::load(in_dim, 1e-5, vb.pp("0"))?,
            fc1: linear(in_dim, hidden_dim, vb.pp("1"))?,
            fc2: linear(hidden_dim, out_dim, vb.pp("3"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self
            .fc2
            .forward(&self.fc1.forward(&self.ln.forward(x)?)?.gelu_erf()?)?)
    }
}

#[derive(Debug, Clone)]
pub struct BoxPredictionV3 {
    pub top: f64,
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
    pub confidence: f64,
    pub mask_logits: Tensor,
    pub mask_prob: Tensor,
}

impl BoxPredictionV3 {
    pub fn box_xyxy(&self) -> [f64; 4] {
        [self.left, self.top, self.right, self.bottom]
    }

    pub fn box_tlbr(&self) -> [f64; 4] {
        [self.top, self.left, self.bottom, self.right]
    }

    pub fn conf_logit(&self) -> f64 {
        let p = self.confidence.clamp(1e-7, 1.0 - 1e-7);
        (p / (1.0 - p)).ln()
    }
}

/// Bridge-free 2-level UNet/FPN high-res skip localization head (`box_head_version=3`).
pub struct SpatialBoxHeadV3 {
    ctx_proj: LnLinear,
    coarse_coord_proj: Mlp2,
    coarse_conv: SepConv2dBlockV3,

    vis_proj: LnLinear,
    vis_raw_proj: Linear,
    mag_proj: Linear,
    hi_coord_proj: Mlp2,

    fpn_fuse_w: Tensor,
    fpn_fuse_b: Tensor,
    fpn_fuse_gn: GroupNorm,
    fpn_conv1: SepConv2dBlockV3,
    fpn_conv2: SepConv2dBlockV3,

    mask_c0_w: Tensor,
    mask_c0_b: Tensor,
    mask_gn: GroupNorm,
    mask_c3_w: Tensor,
    mask_c3_b: Tensor,

    y_head: LnMlp2,
    x_head: LnMlp2,
    mask_to_y_edges: Option<(Tensor, Tensor)>,
    mask_to_x_edges: Option<(Tensor, Tensor)>,
    summary_proj: LnLinear,
    conf_head: LnMlp2,
    cross_ref_fpn_proj: Option<(Tensor, Tensor)>,
    cross_ref_mask_proj: Option<(Tensor, Tensor)>,
    cross_ref_conf_proj: Option<Linear>,

    pub hidden_dim: usize,
}

impl SpatialBoxHeadV3 {
    pub fn load(
        vis_dim: usize,
        text_dim: usize,
        hidden_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let ctx_proj = LnLinear::load(text_dim, hidden_dim, 1e-5, vb.pp("ctx_proj"))?;
        let coarse_coord_proj = Mlp2::load(4, hidden_dim, hidden_dim, vb.pp("coarse_coord_proj"))?;
        let coarse_conv = SepConv2dBlockV3::load(hidden_dim, 1, vb.pp("coarse_conv"))?;

        let vis_proj = LnLinear::load(vis_dim, hidden_dim, 1e-5, vb.pp("vis_proj"))?;
        let vis_raw_proj = linear_no_bias(vis_dim, hidden_dim, vb.pp("vis_raw_proj"))?;
        let mag_proj = linear(1, hidden_dim, vb.pp("mag_proj"))?;
        let hi_coord_proj = Mlp2::load(4, hidden_dim, hidden_dim, vb.pp("hi_coord_proj"))?;

        let fpn_fuse_w = vb
            .get((hidden_dim, hidden_dim * 2, 1, 1), "fpn_fuse.0.weight")?
            .to_dtype(DType::F32)?;
        let fpn_fuse_b = vb
            .get(hidden_dim, "fpn_fuse.0.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, hidden_dim, 1, 1))?;
        let fpn_fuse_gn =
            GroupNorm::load(choose_gn_groups(hidden_dim, 8), hidden_dim, 1e-5, vb.pp("fpn_fuse.1"))?;
        let fpn_conv1 = SepConv2dBlockV3::load(hidden_dim, 1, vb.pp("fpn_conv1"))?;
        let fpn_conv2 = SepConv2dBlockV3::load(hidden_dim, 2, vb.pp("fpn_conv2"))?;

        let mask_mid = (hidden_dim / 2).max(16);
        let mask_c0_w = vb
            .get((mask_mid, hidden_dim, 3, 3), "mask_head.0.weight")?
            .to_dtype(DType::F32)?;
        let mask_c0_b = vb
            .get(mask_mid, "mask_head.0.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, mask_mid, 1, 1))?;
        let mask_gn =
            GroupNorm::load(choose_gn_groups(mask_mid, 8), mask_mid, 1e-5, vb.pp("mask_head.1"))?;
        let mask_c3_w = vb
            .get((1, mask_mid, 1, 1), "mask_head.3.weight")?
            .to_dtype(DType::F32)?;
        let mask_c3_b = vb
            .get(1, "mask_head.3.bias")?
            .to_dtype(DType::F32)?
            .reshape((1, 1, 1, 1))?;

        let edge_in = hidden_dim * 3 + 2;
        let y_head = LnMlp2::load(edge_in, hidden_dim, 4, vb.pp("y_head"))?;
        let x_head = LnMlp2::load(edge_in, hidden_dim, 4, vb.pp("x_head"))?;
        let mask_to_y_edges = Self::load_opt_conv1d_2x2(&vb, "mask_to_y_edges")?;
        let mask_to_x_edges = Self::load_opt_conv1d_2x2(&vb, "mask_to_x_edges")?;
        let summary_proj = LnLinear::load(text_dim, hidden_dim, 1e-5, vb.pp("summary_proj"))?;
        let conf_head = LnMlp2::load(hidden_dim * 2 + 10, hidden_dim, 1, vb.pp("conf_head"))?;
        let cross_ref_fpn_proj = if vb.pp("cross_ref_fpn_proj").contains_tensor("weight") {
            let w = vb.pp("cross_ref_fpn_proj").get((hidden_dim, 4, 1, 1), "weight")?.to_dtype(DType::F32)?;
            let b = vb.pp("cross_ref_fpn_proj").get(hidden_dim, "bias")?.to_dtype(DType::F32)?.reshape((1, hidden_dim, 1, 1))?;
            Some((w, b))
        } else {
            None
        };
        let cross_ref_mask_proj = if vb.pp("cross_ref_mask_proj").contains_tensor("weight") {
            let w = vb.pp("cross_ref_mask_proj").get((1, 4, 1, 1), "weight")?.to_dtype(DType::F32)?;
            let b = vb.pp("cross_ref_mask_proj").get(1, "bias")?.to_dtype(DType::F32)?.reshape((1, 1, 1, 1))?;
            Some((w, b))
        } else {
            None
        };
        let cross_ref_conf_proj = if vb.pp("cross_ref_conf_proj").contains_tensor("weight") {
            Some(linear(4, 1, vb.pp("cross_ref_conf_proj"))?)
        } else {
            None
        };

        Ok(Self {
            ctx_proj,
            coarse_coord_proj,
            coarse_conv,
            vis_proj,
            vis_raw_proj,
            mag_proj,
            hi_coord_proj,
            fpn_fuse_w,
            fpn_fuse_b,
            fpn_fuse_gn,
            fpn_conv1,
            fpn_conv2,
            mask_c0_w,
            mask_c0_b,
            mask_gn,
            mask_c3_w,
            mask_c3_b,
            y_head,
            x_head,
            mask_to_y_edges,
            mask_to_x_edges,
            summary_proj,
            conf_head,
            cross_ref_fpn_proj,
            cross_ref_mask_proj,
            cross_ref_conf_proj,
            hidden_dim,
        })
    }

    fn make_2d_coords(h: usize, w: usize, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let ys: Vec<f32> = (0..h).map(|i| (i as f32 + 0.5) / (h as f32)).collect();
        let xs: Vec<f32> = (0..w).map(|j| (j as f32 + 0.5) / (w as f32)).collect();
        let mut coords = Vec::with_capacity(h * w * 4);
        for &y in &ys {
            for &x in &xs {
                coords.push(y);
                coords.push(x);
                coords.push(y - 0.5);
                coords.push(x - 0.5);
            }
        }
        Ok((
            Tensor::from_vec(ys, h, device)?,
            Tensor::from_vec(xs, w, device)?,
            Tensor::from_vec(coords, (h * w, 4), device)?,
        ))
    }

    fn edge_sharpness(p: &Tensor) -> Result<(Tensor, Tensor)> {
        let n = p.dim(0)?;
        let denom = (n.max(2) as f64).ln().max(1e-6);
        let log_p = p.clamp(1e-8, f64::INFINITY)?.log()?;
        let ent = ((p * log_p)?.sum_all()?.neg()? / denom)?;
        let peak = p.max_all()?;
        let sharp = (1.0 - ent)?;
        Ok((peak, sharp))
    }

    fn load_opt_conv1d_2x2(vb: &VarBuilder, name: &str) -> Result<Option<(Tensor, Tensor)>> {
        let sub = vb.pp(name);
        if !sub.contains_tensor("weight") {
            return Ok(None);
        }
        let w = sub.get((2, 2, 5), "weight")?.to_dtype(DType::F32)?;
        let b = sub.get(2, "bias")?.to_dtype(DType::F32)?.reshape((1, 2, 1))?;
        Ok(Some((w, b)))
    }

    fn apply_mask_to_edges(
        conv: &Option<(Tensor, Tensor)>,
        logits: &Tensor,
        mask_amax: &Tensor,
        mask_mean: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let mut lo = logits.i((.., 0))?;
        let mut hi = logits.i((.., 1))?;
        if let Some((w, b)) = conv {
            let m_in = Tensor::stack(&[mask_amax, mask_mean], 0)?.unsqueeze(0)?;
            let m_edge = m_in.conv1d(w, 2, 1, 1, 1)?.broadcast_add(b)?.squeeze(0)?;
            lo = (lo + m_edge.i(0)?)?;
            hi = (hi + m_edge.i(1)?)?;
        }
        Ok((lo, hi))
    }

    pub fn compute_cross_ref_sim_maps(
        scene_patches: &Tensor,
        hp: usize,
        wp: usize,
        ref_grids: &[(&Tensor, usize, usize)],
    ) -> Result<(Tensor, Tensor)> {
        let dev = scene_patches.device();
        if ref_grids.is_empty() {
            return Ok((
                Tensor::zeros((1, 4, hp, wp), DType::F32, dev)?,
                Tensor::zeros(4, DType::F32, dev)?,
            ));
        }
        let sp = scene_patches.narrow(0, 0, hp * wp)?.to_dtype(DType::F32)?;
        let sp_norm = sp.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-6, f64::INFINITY)?;
        let scene_n = sp.broadcast_div(&sp_norm)?;

        let mut per_ref: Vec<Tensor> = Vec::with_capacity(ref_grids.len());
        for &(r_p, rh, rw) in ref_grids {
            if rh == 0 || rw == 0 || r_p.dim(0)? < rh * rw {
                continue;
            }
            let rp = r_p.narrow(0, 0, rh * rw)?.to_dtype(DType::F32)?;
            let rp_norm = rp.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-6, f64::INFINITY)?;
            let rn = rp.broadcast_div(&rp_norm)?;
            let sim = scene_n.matmul(&rn.t()?)?; // [hp*wp, rh*rw]

            let (s_max, s_top3, s_mean) = if rh >= 3 && rw >= 3 {
                let mut int_idx = Vec::with_capacity((rh - 2) * (rw - 2));
                let mut brd_idx = Vec::with_capacity(rh * rw);
                for y in 0..rh {
                    for x in 0..rw {
                        let idx = (y * rw + x) as u32;
                        if y > 0 && y + 1 < rh && x > 0 && x + 1 < rw {
                            int_idx.push(idx);
                        } else {
                            brd_idx.push(idx);
                        }
                    }
                }
                let int_t = Tensor::from_slice(&int_idx, int_idx.len(), dev)?;
                let brd_t = Tensor::from_slice(&brd_idx, brd_idx.len(), dev)?;
                let s_int = sim.index_select(&int_t, 1)?;
                let s_brd_half = (sim.index_select(&brd_t, 1)?.mean(1)? * 0.5)?;
                let s_max = (s_int.max(1)? - &s_brd_half)?;
                let k3 = 3usize.min(int_idx.len());
                let s_top3 = if k3 == int_idx.len() {
                    (s_int.mean(1)? - &s_brd_half)?
                } else {
                    // top-k mean per row
                    let rows = s_int.to_vec2::<f32>()?;
                    let mut top3_v = Vec::with_capacity(rows.len());
                    for mut r in rows {
                        r.sort_by(|a, b| b.total_cmp(a));
                        let m: f32 = r[..k3].iter().sum::<f32>() / (k3 as f32);
                        top3_v.push(m);
                    }
                    (Tensor::from_vec(top3_v, hp * wp, dev)? - &s_brd_half)?
                };
                let s_mean = (s_int.mean(1)? - &s_brd_half)?;
                (s_max, s_top3, s_mean)
            } else {
                let s_max = sim.max(1)?;
                let n_r = rh * rw;
                let k3 = 3usize.min(n_r);
                let s_top3 = if k3 == n_r {
                    sim.mean(1)?
                } else {
                    let rows = sim.to_vec2::<f32>()?;
                    let mut top3_v = Vec::with_capacity(rows.len());
                    for mut r in rows {
                        r.sort_by(|a, b| b.total_cmp(a));
                        top3_v.push(r[..k3].iter().sum::<f32>() / (k3 as f32));
                    }
                    Tensor::from_vec(top3_v, hp * wp, dev)?
                };
                let s_mean = sim.mean(1)?;
                (s_max, s_top3, s_mean)
            };

            let s_diff = s_max.broadcast_sub(&s_max.mean_keepdim(0)?)?;
            let s_std = s_diff.sqr()?.mean_keepdim(0)?.sqrt()?.clamp(1e-4, f64::INFINITY)?;
            let s_z = s_diff.broadcast_div(&s_std)?;
            let map4 = Tensor::stack(&[&s_max, &s_top3, &s_mean, &s_z], 0)?.reshape((4, hp, wp))?;
            per_ref.push(map4);
        }
        if per_ref.is_empty() {
            return Ok((
                Tensor::zeros((1, 4, hp, wp), DType::F32, dev)?,
                Tensor::zeros(4, DType::F32, dev)?,
            ));
        }
        let stacked = Tensor::stack(&per_ref.iter().collect::<Vec<_>>(), 0)?; // [R, 4, hp, wp]
        let sim_4 = stacked.max(0)?; // [4, hp, wp]
        let s0 = sim_4.i(0)?.flatten_all()?.max_all()?;
        let s1 = sim_4.i(1)?.flatten_all()?.max_all()?;
        let s2 = sim_4.i(2)?.flatten_all()?.mean_all()?;
        let s3 = sim_4.i(3)?.flatten_all()?.max_all()?;
        let stats = Tensor::stack(&[&s0, &s1, &s2, &s3], 0)?;
        Ok((sim_4.unsqueeze(0)?, stats))
    }

    pub fn compute_adaptive_peak_radii(
        mask_prob: &Tensor,
        ry: usize,
        rx: usize,
    ) -> Result<(f64, f64, f64, f64)> {
        let (hp, wp) = mask_prob.dims2()?;
        let mp = mask_prob.flatten_all()?.to_vec1::<f32>()?;
        let thr = 0.20f32.max(mp[ry * wp + rx] * 0.50);
        let mut vis = vec![false; hp * wp];
        vis[ry * wp + rx] = true;
        let mut stack = vec![(ry, rx)];
        let (mut min_y, mut max_y, mut min_x, mut max_x) = (ry, ry, rx, rx);
        while let Some((y, x)) = stack.pop() {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            for (ny, nx) in [
                (y.wrapping_sub(1), x),
                (y + 1, x),
                (y, x.wrapping_sub(1)),
                (y, x + 1),
            ] {
                if ny < hp && nx < wp {
                    let idx = ny * wp + nx;
                    if !vis[idx] && mp[idx] >= thr {
                        vis[idx] = true;
                        stack.push((ny, nx));
                    }
                }
            }
        }
        let py = (ry as f64 + 0.5) / (hp as f64);
        let px = (rx as f64 + 0.5) / (wp as f64);
        const PAD: f64 = 0.06;
        const MIN_R: f64 = 0.14;
        let r_top = ((py - (min_y as f64) / (hp as f64)) + PAD).clamp(MIN_R, 1.0);
        let r_bot = ((((max_y + 1) as f64) / (hp as f64) - py) + PAD).clamp(MIN_R, 1.0);
        let r_left = ((px - (min_x as f64) / (wp as f64)) + PAD).clamp(MIN_R, 1.0);
        let r_right = ((((max_x + 1) as f64) / (wp as f64) - px) + PAD).clamp(MIN_R, 1.0);
        Ok((r_top, r_bot, r_left, r_right))
    }

    pub fn peak_window_edges(
        lo_logits: &Tensor,
        hi_logits: &Tensor,
        coords: &Tensor,
        peak: f64,
        r_lo: f64,
        r_hi: f64,
        pen: f64,
    ) -> Result<(Tensor, Tensor)> {
        let lo_w = ((lo_logits - ((coords - peak)?.relu()? * pen)?)?
            - (((peak - coords)? - r_lo)?.relu()? * pen)?)?;
        let hi_w = ((hi_logits - ((peak - coords)?.relu()? * pen)?)?
            - (((coords - peak)? - r_hi)?.relu()? * pen)?)?;
        Ok((ops::softmax(&lo_w, 0)?, ops::softmax(&hi_w, 0)?))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_single(
        &self,
        ctx_vis: &Tensor,
        hg: usize,
        wg: usize,
        vis_patches: &Tensor,
        hp: usize,
        wp: usize,
        query_summary: Option<&Tensor>,
    ) -> Result<BoxPredictionV3> {
        self.forward_single_with_peak_window(
            ctx_vis,
            hg,
            wg,
            vis_patches,
            hp,
            wp,
            query_summary,
            false,
        )
    }

    /// Forward pass with optional zero-param peak-windowed half-plane edge prior
    /// (`max_r=1.0, pen=35.0`), enabled for cross-image / reference-guided passes.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_with_peak_window(
        &self,
        ctx_vis: &Tensor,
        hg: usize,
        wg: usize,
        vis_patches: &Tensor,
        hp: usize,
        wp: usize,
        query_summary: Option<&Tensor>,
        peak_windowed: bool,
    ) -> Result<BoxPredictionV3> {
        self.forward_single_with_ref_grids(
            ctx_vis,
            hg,
            wg,
            vis_patches,
            hp,
            wp,
            query_summary,
            peak_windowed,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_with_ref_grids(
        &self,
        ctx_vis: &Tensor,
        hg: usize,
        wg: usize,
        vis_patches: &Tensor,
        hp: usize,
        wp: usize,
        query_summary: Option<&Tensor>,
        peak_windowed: bool,
        ref_vis_grids: Option<&[(&Tensor, usize, usize)]>,
    ) -> Result<BoxPredictionV3> {
        if hg == 0 || wg == 0 || hp == 0 || wp == 0 {
            bail!("Grid dims must be > 0, got coarse=({hg},{wg}) hi=({hp},{wp})");
        }
        let dev = ctx_vis.device();
        let d = self.hidden_dim;
        let cv = ctx_vis.narrow(0, 0, hg * wg)?.to_dtype(DType::F32)?;
        let vp = vis_patches.narrow(0, 0, hp * wp)?.to_dtype(DType::F32)?;

        // Level 1: Coarse contextualized UltraBERT visual grid [1, D, hg, wg]
        let (_, _, coarse_coords) = Self::make_2d_coords(hg, wg, dev)?;
        let coarse_feat = (self.ctx_proj.forward(&cv)? + self.coarse_coord_proj.forward(&coarse_coords)?)?;
        let coarse_2d = coarse_feat
            .reshape((hg, wg, d))?
            .permute((2, 0, 1))?
            .unsqueeze(0)?;
        let coarse_2d = self.coarse_conv.forward(&coarse_2d)?;
        let coarse_up = interpolate_bilinear_2d_chw(&coarse_2d.squeeze(0)?, hp, wp)?.unsqueeze(0)?;

        // Level 2: Pre-shuffle high-res SigLIP2 skip [1, D, hp, wp]
        let vp_norm = vp.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let log_mag = (vp_norm + 1.0)?.log()?;
        let mag_mean = log_mag.mean_keepdim(0)?;
        let mag_diff = log_mag.broadcast_sub(&mag_mean)?;
        let mag_std = mag_diff
            .sqr()?
            .mean_keepdim(0)?
            .sqrt()?
            .clamp(1e-4, f64::INFINITY)?;
        let log_mag_norm = mag_diff.broadcast_div(&mag_std)?;

        let (ys_t, xs_t, hi_coords) = Self::make_2d_coords(hp, wp, dev)?;
        let hi_feat = (self.vis_proj.forward(&vp)?
            + self.vis_raw_proj.forward(&(&vp * 0.04)?)?
            + self.mag_proj.forward(&log_mag_norm)?
            + self.hi_coord_proj.forward(&hi_coords)?)?;
        let hi_skip = hi_feat
            .reshape((hp, wp, d))?
            .permute((2, 0, 1))?
            .unsqueeze(0)?;

        // 2-level UNet/FPN fusion
        let fused_in = Tensor::cat(&[&coarse_up, &hi_skip], 1)?;
        let fused = fused_in
            .conv2d(&self.fpn_fuse_w, 0, 1, 1, 1)?
            .broadcast_add(&self.fpn_fuse_b)?;
        let fused = self.fpn_fuse_gn.forward(&fused)?.gelu_erf()?;
        let mut f_2d = self.fpn_conv2.forward(&self.fpn_conv1.forward(&fused)?)?.squeeze(0)?;

        // Optional cross-image SigLIP2 similarity shortcut (exact 0.0 single-image passthrough when None)
        let mut cross_ref_mask_delta: Option<Tensor> = None;
        let mut cross_ref_conf_delta: Option<Tensor> = None;
        if let Some(refs) = ref_vis_grids.filter(|r| !r.is_empty()) {
            let (sim_map_4, sim_stats_4) = Self::compute_cross_ref_sim_maps(&vp, hp, wp, refs)?;
            if let Some((ref w, ref b)) = self.cross_ref_fpn_proj {
                let fpn_delta = sim_map_4.conv2d(w, 0, 1, 1, 1)?.broadcast_add(b)?.squeeze(0)?;
                f_2d = (f_2d + fpn_delta)?;
            }
            if let Some((ref w, ref b)) = self.cross_ref_mask_proj {
                let m_delta = sim_map_4.conv2d(w, 0, 1, 1, 1)?.broadcast_add(b)?.squeeze(0)?.squeeze(0)?;
                cross_ref_mask_delta = Some(m_delta);
            }
            if let Some(ref c_proj) = self.cross_ref_conf_proj {
                let c_delta = c_proj.forward(&sim_stats_4.unsqueeze(0)?)?.squeeze(0)?.squeeze(0)?;
                cross_ref_conf_delta = Some(c_delta);
            }
        }

        // Dense 2D foreground mask
        let mh = f_2d
            .unsqueeze(0)?
            .conv2d(&self.mask_c0_w, 1, 1, 1, 1)?
            .broadcast_add(&self.mask_c0_b)?;
        let mh = self.mask_gn.forward(&mh)?.gelu_erf()?;
        let mut mask_logits = mh
            .conv2d(&self.mask_c3_w, 0, 1, 1, 1)?
            .broadcast_add(&self.mask_c3_b)?
            .squeeze(0)?
            .squeeze(0)?;
        if let Some(ref m_delta) = cross_ref_mask_delta {
            mask_logits = (mask_logits + m_delta)?;
        }
        let mask_prob = ops::sigmoid(&mask_logits)?;
        let f_masked = f_2d.broadcast_mul(&mask_prob.unsqueeze(0)?)?;

        // Mask-gated 1D marginal edge features
        let y_feat = Tensor::cat(
            &[
                &f_2d.mean(2)?,
                &f_2d.max(2)?,
                &f_masked.mean(2)?,
                &mask_prob.mean(1)?.unsqueeze(0)?,
                &mask_prob.max(1)?.unsqueeze(0)?,
            ],
            0,
        )?
        .t()?
        .contiguous()?;
        let x_feat = Tensor::cat(
            &[
                &f_2d.mean(1)?,
                &f_2d.max(1)?,
                &f_masked.mean(1)?,
                &mask_prob.mean(0)?.unsqueeze(0)?,
                &mask_prob.max(0)?.unsqueeze(0)?,
            ],
            0,
        )?
        .t()?
        .contiguous()?;

        let y_out = self.y_head.forward(&y_feat)?;
        let x_out = self.x_head.forward(&x_feat)?;

        let (y_top_logits, y_bot_logits) = Self::apply_mask_to_edges(
            &self.mask_to_y_edges,
            &y_out,
            &mask_logits.max(1)?,
            &mask_prob.mean(1)?,
        )?;
        let (x_left_logits, x_right_logits) = Self::apply_mask_to_edges(
            &self.mask_to_x_edges,
            &x_out,
            &mask_logits.max(0)?,
            &mask_prob.mean(0)?,
        )?;

        let p_top_sharp = ops::softmax(&y_top_logits, 0)?;
        let p_bot_sharp = ops::softmax(&y_bot_logits, 0)?;
        let p_left_sharp = ops::softmax(&x_left_logits, 0)?;
        let p_right_sharp = ops::softmax(&x_right_logits, 0)?;

        let (p_top, p_bot, p_left, p_right) = if peak_windowed {
            let peak_flat = mask_logits.flatten_all()?.argmax(0)?.to_scalar::<u32>()? as usize;
            let ry_peak = peak_flat / wp;
            let rx_peak = peak_flat % wp;
            let py_peak = (ry_peak as f64 + 0.5) / (hp as f64);
            let px_peak = (rx_peak as f64 + 0.5) / (wp as f64);
            let (r_top, r_bot, r_left, r_right) =
                Self::compute_adaptive_peak_radii(&mask_prob, ry_peak, rx_peak)?;
            const PEN: f64 = 35.0;
            let (pt, pb) = Self::peak_window_edges(&y_top_logits, &y_bot_logits, &ys_t, py_peak, r_top, r_bot, PEN)?;
            let (pl, pr) = Self::peak_window_edges(&x_left_logits, &x_right_logits, &xs_t, px_peak, r_left, r_right, PEN)?;
            (pt, pb, pl, pr)
        } else {
            (
                p_top_sharp.clone(),
                p_bot_sharp.clone(),
                p_left_sharp.clone(),
                p_right_sharp.clone(),
            )
        };

        let dy = 0.5 / (hp as f64);
        let dx = 0.5 / (wp as f64);
        let top_raw = (&p_top * (&ys_t + (y_out.i((.., 2))?.tanh()? * dy)?)?)?.sum_all()?;
        let bot_raw = (&p_bot * (&ys_t + (y_out.i((.., 3))?.tanh()? * dy)?)?)?.sum_all()?;
        let left_raw = (&p_left * (&xs_t + (x_out.i((.., 2))?.tanh()? * dx)?)?)?.sum_all()?;
        let right_raw = (&p_right * (&xs_t + (x_out.i((.., 3))?.tanh()? * dx)?)?)?.sum_all()?;

        let top_t = top_raw.minimum(&bot_raw)?.clamp(0.0, 0.995)?;
        let bot_t = top_raw.maximum(&bot_raw)?.clamp(0.005, 1.0)?;
        let left_t = left_raw.minimum(&right_raw)?.clamp(0.0, 0.995)?;
        let right_t = left_raw.maximum(&right_raw)?.clamp(0.005, 1.0)?;

        let top_f = top_t.to_scalar::<f32>()? as f64;
        let bot_f = bot_t.to_scalar::<f32>()? as f64;
        let left_f = left_t.to_scalar::<f32>()? as f64;
        let right_f = right_t.to_scalar::<f32>()? as f64;

        // Soft inside-box pooling + distribution sharpness stats -> calibrated confidence
        let in_y = (ops::sigmoid(&((&ys_t - top_f)? * (hp as f64 * 2.0))?)?
            * ops::sigmoid(&((bot_f - &ys_t)? * (hp as f64 * 2.0))?)?)?;
        let in_x = (ops::sigmoid(&((&xs_t - left_f)? * (wp as f64 * 2.0))?)?
            * ops::sigmoid(&((right_f - &xs_t)? * (wp as f64 * 2.0))?)?)?;
        let box_w_raw = in_y.unsqueeze(1)?.matmul(&in_x.unsqueeze(0)?)?;
        let box_w = box_w_raw.broadcast_div(&box_w_raw.sum_all()?.clamp(1e-6, f64::INFINITY)?)?;
        let region_feat = f_2d
            .broadcast_mul(&box_w.unsqueeze(0)?)?
            .sum(2)?
            .sum(1)?;

        let ctx_summary = match query_summary {
            Some(qs) => {
                let qf = qs.to_dtype(DType::F32)?;
                let q1 = if qf.rank() == 2 { qf.mean(0)? } else { qf };
                self.summary_proj.forward(&q1.unsqueeze(0)?)?.squeeze(0)?
            }
            None => coarse_2d.squeeze(0)?.mean(2)?.mean(1)?,
        };

        let (s_t, e_t) = Self::edge_sharpness(&p_top_sharp)?;
        let (s_b, e_b) = Self::edge_sharpness(&p_bot_sharp)?;
        let (s_l, e_l) = Self::edge_sharpness(&p_left_sharp)?;
        let (s_r, e_r) = Self::edge_sharpness(&p_right_sharp)?;
        let m_max = mask_prob.max_all()?;
        let m_in = (&mask_prob * &box_w)?.sum_all()?;
        let stats = Tensor::stack(
            &[&s_t, &e_t, &s_b, &e_b, &s_l, &e_l, &s_r, &e_r, &m_max, &m_in],
            0,
        )?;
        let conf_in = Tensor::cat(&[&region_feat, &ctx_summary, &stats], 0)?.unsqueeze(0)?;
        let mut conf_logit = self.conf_head.forward(&conf_in)?.squeeze(0)?.squeeze(0)?;
        if let Some(ref c_delta) = cross_ref_conf_delta {
            conf_logit = (conf_logit + c_delta)?;
        }
        let confidence = ops::sigmoid(&conf_logit)?.to_scalar::<f32>()? as f64;

        Ok(BoxPredictionV3 {
            top: top_f,
            left: left_f,
            bottom: bot_f,
            right: right_f,
            confidence,
            mask_logits,
            mask_prob,
        })
    }

    /// Slice `[target_coord.content_start..target_coord.content_end]` from `UltraBERT`
    /// `last_hidden_state` (`[L, H]` or `[1, L, H]`) and predict box.
    pub fn forward_from_sequence(
        &self,
        last_hidden_state: &Tensor,
        target_coord: &InlineMediaSpan,
        vis_patches: &Tensor,
        query_summary: Option<&Tensor>,
    ) -> Result<BoxPredictionV3> {
        self.forward_from_sequence_with_ref(
            last_hidden_state,
            target_coord,
            vis_patches,
            query_summary,
            false,
        )
    }

    /// `last_hidden_state` (`[L, H]` or `[1, L, H]`) and predict box, with optional
    /// peak-windowed edge prior when `has_ref_vis` is true.
    pub fn forward_from_sequence_with_ref(
        &self,
        last_hidden_state: &Tensor,
        target_coord: &InlineMediaSpan,
        vis_patches: &Tensor,
        query_summary: Option<&Tensor>,
        has_ref_vis: bool,
    ) -> Result<BoxPredictionV3> {
        if target_coord.modality != MediaModality::Image {
            bail!(
                "SpatialBoxHeadV3 requires an Image target_coord, got {:?}",
                target_coord.modality
            );
        }
        let seq = if last_hidden_state.rank() == 3 {
            last_hidden_state.i(0)?
        } else {
            last_hidden_state.clone()
        };
        let expected = target_coord.hg * target_coord.wg;
        let actual = target_coord.num_content_tokens();
        if actual != expected {
            bail!(
                "Spliced target span {:?} has {actual} tokens, expected hg*wg={expected}",
                target_coord.key
            );
        }
        let ctx_vis = seq.narrow(0, target_coord.content_start, actual)?;
        self.forward_single_with_peak_window(
            &ctx_vis,
            target_coord.hg,
            target_coord.wg,
            vis_patches,
            target_coord.hp,
            target_coord.wp,
            query_summary,
            has_ref_vis,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_backward_compat_and_box_guard() -> Result<()> {
        let legacy: EarlyInlineMediaConfig = serde_json::from_str("{}")?;
        assert_eq!(legacy.fusion_mode, FusionMode::Bridge);
        assert_eq!(legacy.default_image_tokens, 64);
        assert_eq!(legacy.highres_box_tokens, 144);
        assert_eq!(legacy.shared_state_sdpa_max_len, 1024);

        let mut bad = EarlyInlineMediaConfig::default();
        bad.has_vision_fusion = true;
        assert!(bad.validate().is_err());

        // #175 FullBidirectionalBox guard: box NEVER uses DenseSdpaPacked even when len <= 1024.
        assert_eq!(
            select_serving_attention_path(320, 1024, Some("box")),
            ServingAttentionPath::FullBidirectionalBox
        );
        assert_eq!(
            select_serving_attention_path(320, 1024, Some("BOX")),
            ServingAttentionPath::FullBidirectionalBox
        );
        assert_eq!(
            select_serving_attention_path(609, 1024, Some("choice")),
            ServingAttentionPath::DenseSdpaPacked
        );
        assert_eq!(
            select_serving_attention_path(1200, 1024, Some("score")),
            ServingAttentionPath::MediaCacheVarlen
        );
        Ok(())
    }

    #[test]
    fn test_parameterized_pooling_kernel_size_k2_vs_k3() -> Result<()> {
        let omni_grid = compute_spatial_box_grid(24, 24, 2)?;
        assert_eq!(omni_grid.hg, 12);
        assert_eq!(omni_grid.wg, 12);
        assert_eq!(omni_grid.pooled_token_count(), 144);
        assert_eq!(omni_grid.raw_patch_count(), 576);
        omni_grid.validate_contextual_len("scene", 144)?;
        assert!(omni_grid.validate_contextual_len("scene", 145).is_err());

        // EG2 default: pooling_kernel_size=3 producing 14x20 = 280 tokens from 42x60=2520 patches.
        let eg2_cfg = EarlyInlineMediaConfig::for_eg2(3);
        eg2_cfg.validate()?;
        assert_eq!(eg2_cfg.pooling_kernel_size(), 3);
        assert_eq!(eg2_cfg.max_raw_patches_for_mode(false), 280 * 9);

        let parsed_alias: EarlyInlineMediaConfig =
            serde_json::from_str(r#"{"pooling_kernel_size":3}"#)?;
        assert_eq!(parsed_alias.pooling_kernel_size(), 3);

        let mut coords: Vec<(i64, i64)> = Vec::new();
        for y in 0..42_i64 {
            for x in 0..60_i64 {
                coords.push((x, y));
            }
        }
        coords.push((-1, -1));
        coords.push((-1, -1));
        let eg2_grid = extract_spatial_box_grid_from_coords(&coords, eg2_cfg.pooling_kernel_size())?;
        assert_eq!(eg2_grid.hp, 42);
        assert_eq!(eg2_grid.wp, 60);
        assert_eq!(eg2_grid.hg, 14);
        assert_eq!(eg2_grid.wg, 20);
        assert_eq!(eg2_grid.pooled_token_count(), 280);
        assert!(extract_spatial_box_grid_from_coords(&[(-1, -1)], 3).is_err());
        Ok(())
    }

    #[test]
    fn test_splice_inline_media_embeds_and_fallback() -> Result<()> {
        let dev = Device::Cpu;
        let h = 8;
        let text_embeds = Tensor::randn(0.0f32, 1.0, (1, 10, h), &dev)?;
        let img_start = Tensor::ones((1, h), DType::F32, &dev)?;
        let img_end = (Tensor::ones((1, h), DType::F32, &dev)? * 2.0)?;
        let aud_start = (Tensor::ones((1, h), DType::F32, &dev)? * 3.0)?;
        let aud_end = (Tensor::ones((1, h), DType::F32, &dev)? * 4.0)?;

        let shelf = wrap_media_span(
            "shelf_liquids",
            MediaModality::Image,
            &Tensor::randn(0.0f32, 1.0, (4, h), &dev)?,
            &img_start,
            &img_end,
            4,
            4,
            2,
            2,
        )?;
        let water = wrap_media_span(
            "water_molecule",
            MediaModality::Image,
            &Tensor::randn(0.0f32, 1.0, (4, h), &dev)?,
            &img_start,
            &img_end,
            4,
            4,
            2,
            2,
        )?;
        let audio = wrap_media_span(
            "ambient_clip",
            MediaModality::Audio,
            &Tensor::randn(0.0f32, 1.0, (3, h), &dev)?,
            &aud_start,
            &aud_end,
            0,
            0,
            0,
            0,
        )?;

        let phs = vec![
            PlaceholderSpan::new("shelf_liquids", 2, 4)?,
            PlaceholderSpan::new("water_molecule", 7, 9)?,
        ];
        // Text: [0,1] <shelf(2..4)> [4,5,6] <water(7..9)> [9], audio fallback at pos 1
        let spliced = splice_inline_media_embeds(&text_embeds, &phs, &[shelf, water, audio], 1)?;
        // Expected len: 10 - 2 - 2 + (6 + 6 + 5) = 23
        assert_eq!(spliced.seq_len()?, 23);
        assert_eq!(spliced.inline_spans_candle.len(), 3);

        let a_coord = spliced.coord_for("ambient_clip", 0)?;
        assert!(!a_coord.was_inline);
        assert_eq!((a_coord.start, a_coord.end, a_coord.content_start, a_coord.content_end), (1, 6, 2, 5));

        let s_coord = spliced.coord_for("shelf_liquids", 0)?;
        assert!(s_coord.was_inline);
        assert_eq!((s_coord.start, s_coord.end, s_coord.content_start, s_coord.content_end), (7, 13, 8, 12));

        let w_coord = spliced.coord_for("water_molecule", 0)?;
        assert!(w_coord.was_inline);
        assert_eq!((w_coord.start, w_coord.end, w_coord.content_start, w_coord.content_end), (16, 22, 17, 21));

        assert_eq!(spliced.remap_span(4, 7)?, (13, 16));
        Ok(())
    }

    #[test]
    fn test_shared_state_mask_sparsity_and_box_guard() -> Result<()> {
        let dev = Device::Cpu;
        let prefix_len = 4;
        let q_lens = [2, 3, 2];
        let total = 11;

        let mask = build_shared_state_block_diag_mask_checked(
            prefix_len,
            &q_lens,
            Some(&["choice", "score", "noul"]),
            1024,
            &dev,
        )?;
        assert_eq!(mask.dims4()?, (1, 1, total, total));
        let rows: Vec<Vec<f32>> = mask.squeeze(0)?.squeeze(0)?.to_vec2()?;

        // Prefix rows: attend to [0..4), masked on [4..11)
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(rows[r][c], 0.0);
            }
            for c in 4..total {
                assert!(rows[r][c] < -1e8);
            }
        }
        // q0 [4..6): attends to [0..4) and [4..6), masked on [6..11)
        for r in 4..6 {
            for c in 0..6 {
                assert_eq!(rows[r][c], 0.0);
            }
            for c in 6..total {
                assert!(rows[r][c] < -1e8);
            }
        }
        // q1 [6..9): attends to [0..4) and [6..9), masked on [4..6) and [9..11)
        for r in 6..9 {
            for c in 0..4 {
                assert_eq!(rows[r][c], 0.0);
            }
            for c in 4..6 {
                assert!(rows[r][c] < -1e8);
            }
            for c in 6..9 {
                assert_eq!(rows[r][c], 0.0);
            }
            for c in 9..total {
                assert!(rows[r][c] < -1e8);
            }
        }

        // #175 guard: any "box" question must error
        assert!(build_shared_state_block_diag_mask_checked(
            prefix_len,
            &q_lens,
            Some(&["choice", "box", "noul"]),
            1024,
            &dev,
        )
        .is_err());

        let pos = build_shared_state_position_ids(prefix_len, &q_lens, &dev)?.to_vec1::<u32>()?;
        assert_eq!(pos, vec![0, 1, 2, 3, 4, 5, 4, 5, 6, 4, 5]);
        Ok(())
    }

    #[test]
    fn test_permute_chw_patch_embed_to_hwc_parity() -> Result<()> {
        let dev = Device::Cpu;
        // Out=2, C=3, ph=2, pw=2
        let mut chw_w = Vec::with_capacity(2 * 3 * 2 * 2);
        for o in 0..2 {
            for c in 0..3 {
                for y in 0..2 {
                    for x in 0..2 {
                        chw_w.push(((o * 100 + c * 10 + y * 2 + x) as f32) * 0.1);
                    }
                }
            }
        }
        let w_tensor = Tensor::from_vec(chw_w.clone(), (2, 3, 2, 2), &dev)?;
        let hwc_w = permute_chw_patch_embed_to_hwc(&w_tensor)?;
        assert_eq!(hwc_w.dims2()?, (2, 12));

        // Build matching HWC patch input [y, x, c] (matches media.rs:181)
        let mut hwc_in = Vec::with_capacity(12);
        for y in 0..2 {
            for x in 0..2 {
                for c in 0..3 {
                    hwc_in.push(((c + 1) * (y * 2 + x + 1)) as f32);
                }
            }
        }
        let in_t = Tensor::from_vec(hwc_in.clone(), (1, 12), &dev)?;
        let out = in_t.matmul(&hwc_w.t()?)?.squeeze(0)?.to_vec1::<f32>()?;

        // Compare against direct CHW dot product
        for o in 0..2 {
            let mut expected = 0.0f32;
            for c in 0..3 {
                for y in 0..2 {
                    for x in 0..2 {
                        let w_val = chw_w[o * 12 + c * 4 + y * 2 + x];
                        let x_val = hwc_in[(y * 2 + x) * 3 + c];
                        expected += w_val * x_val;
                    }
                }
            }
            assert!((out[o] - expected).abs() < 1e-5, "out[{o}]={} != {expected}", out[o]);
        }
        Ok(())
    }

    #[test]
    fn test_spatial_box_head_v3_forward_from_sequence() -> Result<()> {
        let dev = Device::Cpu;
        let (vis_dim, text_dim, hidden_dim) = (16, 16, 16);
        let mut t = HashMap::new();

        let add_ln = |t: &mut HashMap<String, Tensor>, p: &str, d: usize| -> Result<()> {
            t.insert(format!("{p}.weight"), Tensor::ones(d, DType::F32, &dev)?);
            t.insert(format!("{p}.bias"), Tensor::zeros(d, DType::F32, &dev)?);
            Ok(())
        };
        let add_lin = |t: &mut HashMap<String, Tensor>, p: &str, out_d: usize, in_d: usize, bias: bool| -> Result<()> {
            t.insert(format!("{p}.weight"), Tensor::randn(0.0f32, 0.05, (out_d, in_d), &dev)?);
            if bias {
                t.insert(format!("{p}.bias"), Tensor::zeros(out_d, DType::F32, &dev)?);
            }
            Ok(())
        };
        let add_sep = |t: &mut HashMap<String, Tensor>, p: &str, d: usize| -> Result<()> {
            t.insert(format!("{p}.dw.weight"), Tensor::randn(0.0f32, 0.05, (d, 1, 3, 3), &dev)?);
            t.insert(format!("{p}.dw.bias"), Tensor::zeros(d, DType::F32, &dev)?);
            add_ln(t, &format!("{p}.gn"), d)?;
            t.insert(format!("{p}.pw1.weight"), Tensor::randn(0.0f32, 0.05, (d * 2, d, 1, 1), &dev)?);
            t.insert(format!("{p}.pw1.bias"), Tensor::zeros(d * 2, DType::F32, &dev)?);
            t.insert(format!("{p}.pw2.weight"), Tensor::randn(0.0f32, 0.05, (d, d * 2, 1, 1), &dev)?);
            t.insert(format!("{p}.pw2.bias"), Tensor::zeros(d, DType::F32, &dev)?);
            Ok(())
        };

        add_ln(&mut t, "ctx_proj.0", text_dim)?;
        add_lin(&mut t, "ctx_proj.1", hidden_dim, text_dim, true)?;
        add_lin(&mut t, "coarse_coord_proj.0", hidden_dim, 4, true)?;
        add_lin(&mut t, "coarse_coord_proj.2", hidden_dim, hidden_dim, true)?;
        add_sep(&mut t, "coarse_conv", hidden_dim)?;

        add_ln(&mut t, "vis_proj.0", vis_dim)?;
        add_lin(&mut t, "vis_proj.1", hidden_dim, vis_dim, true)?;
        add_lin(&mut t, "vis_raw_proj", hidden_dim, vis_dim, false)?;
        add_lin(&mut t, "mag_proj", hidden_dim, 1, true)?;
        add_lin(&mut t, "hi_coord_proj.0", hidden_dim, 4, true)?;
        add_lin(&mut t, "hi_coord_proj.2", hidden_dim, hidden_dim, true)?;

        t.insert("fpn_fuse.0.weight".into(), Tensor::randn(0.0f32, 0.05, (hidden_dim, hidden_dim * 2, 1, 1), &dev)?);
        t.insert("fpn_fuse.0.bias".into(), Tensor::zeros(hidden_dim, DType::F32, &dev)?);
        add_ln(&mut t, "fpn_fuse.1", hidden_dim)?;
        add_sep(&mut t, "fpn_conv1", hidden_dim)?;
        add_sep(&mut t, "fpn_conv2", hidden_dim)?;

        let mask_mid = (hidden_dim / 2).max(16);
        t.insert("mask_head.0.weight".into(), Tensor::randn(0.0f32, 0.05, (mask_mid, hidden_dim, 3, 3), &dev)?);
        t.insert("mask_head.0.bias".into(), Tensor::zeros(mask_mid, DType::F32, &dev)?);
        add_ln(&mut t, "mask_head.1", mask_mid)?;
        t.insert("mask_head.3.weight".into(), Tensor::randn(0.0f32, 0.05, (1, mask_mid, 1, 1), &dev)?);
        t.insert("mask_head.3.bias".into(), Tensor::zeros(1, DType::F32, &dev)?);

        let edge_in = hidden_dim * 3 + 2;
        add_ln(&mut t, "y_head.0", edge_in)?;
        add_lin(&mut t, "y_head.1", hidden_dim, edge_in, true)?;
        add_lin(&mut t, "y_head.3", 4, hidden_dim, true)?;

        add_ln(&mut t, "x_head.0", edge_in)?;
        add_lin(&mut t, "x_head.1", hidden_dim, edge_in, true)?;
        add_lin(&mut t, "x_head.3", 4, hidden_dim, true)?;

        add_ln(&mut t, "summary_proj.0", text_dim)?;
        add_lin(&mut t, "summary_proj.1", hidden_dim, text_dim, true)?;

        add_ln(&mut t, "conf_head.0", hidden_dim * 2 + 10)?;
        add_lin(&mut t, "conf_head.1", hidden_dim, hidden_dim * 2 + 10, true)?;
        add_lin(&mut t, "conf_head.3", 1, hidden_dim, true)?;

        let vb = VarBuilder::from_tensors(t, DType::F32, &dev);
        let head = SpatialBoxHeadV3::load(vis_dim, text_dim, hidden_dim, vb)?;

        let coord = InlineMediaSpan {
            key: "shelf".into(),
            modality: MediaModality::Image,
            start: 1,
            end: 7,
            content_start: 2,
            content_end: 6,
            hp: 4,
            wp: 4,
            hg: 2,
            wg: 2,
            was_inline: true,
        };
        let last_hidden = Tensor::randn(0.0f32, 1.0, (1, 10, text_dim), &dev)?;
        let vis_patches = Tensor::randn(0.0f32, 1.0, (16, vis_dim), &dev)?;
        let pred = head.forward_from_sequence(&last_hidden, &coord, &vis_patches, None)?;

        assert_eq!(pred.mask_logits.dims2()?, (4, 4));
        assert_eq!(pred.mask_prob.dims2()?, (4, 4));
        assert!(0.0 <= pred.top && pred.top <= pred.bottom && pred.bottom <= 1.0);
        assert!(0.0 <= pred.left && pred.left <= pred.right && pred.right <= 1.0);
        assert!(pred.confidence.is_finite() && (0.0..=1.0).contains(&pred.confidence));

        // Unref path must match forward_from_sequence bit-for-bit (0.0 diff)
        let pred_no_ref = head.forward_from_sequence_with_ref(&last_hidden, &coord, &vis_patches, None, false)?;
        assert_eq!(pred.top, pred_no_ref.top);
        assert_eq!(pred.left, pred_no_ref.left);
        assert_eq!(pred.bottom, pred_no_ref.bottom);
        assert_eq!(pred.right, pred_no_ref.right);
        assert_eq!(pred.confidence, pred_no_ref.confidence);

        // Peak-windowed path must produce valid finite bounds & confidence
        let pred_ref = head.forward_from_sequence_with_ref(&last_hidden, &coord, &vis_patches, None, true)?;
        assert!(0.0 <= pred_ref.top && pred_ref.top <= pred_ref.bottom && pred_ref.bottom <= 1.0);
        assert!(0.0 <= pred_ref.left && pred_ref.left <= pred_ref.right && pred_ref.right <= 1.0);
        assert!(pred_ref.confidence.is_finite() && (0.0..=1.0).contains(&pred_ref.confidence));

        // 1. Adaptive 4-connected FWHM radii: tiny 2x2 icon in 8x8 grid with disconnected distractor
        let mut tiny = vec![0.01f32; 64];
        for r in 5..7 {
            for c in 5..7 {
                tiny[r * 8 + c] = 0.90;
            }
        }
        tiny[5 * 8 + 5] = 0.95; // peak at (5, 5)
        tiny[0] = 0.85; // disconnected distractor at (0, 0)
        let tiny_mp = Tensor::from_vec(tiny, (8, 8), &dev)?;
        let (rt, rb, rl, rr) = SpatialBoxHeadV3::compute_adaptive_peak_radii(&tiny_mp, 5, 5)?;
        assert!(rt < 0.25 && rb < 0.25 && rl < 0.25 && rr < 0.25, "expected tight radii for 2x2 icon, got ({rt},{rb},{rl},{rr})");

        // 2. Large 0.85x0.85 component with off-center peak at (6, 6) expands asymmetric radii
        let mut large = vec![0.01f32; 64];
        for r in 0..7 {
            for c in 0..7 {
                large[r * 8 + c] = 0.85;
            }
        }
        large[6 * 8 + 6] = 0.95;
        let large_mp = Tensor::from_vec(large, (8, 8), &dev)?;
        let (lrt, lrb, lrl, lrr) = SpatialBoxHeadV3::compute_adaptive_peak_radii(&large_mp, 6, 6)?;
        assert!(lrt > 0.80 && lrl > 0.80, "expected large top/left expansion, got ({lrt},{lrb},{lrl},{lrr})");
        assert!(lrb < 0.25 && lrr < 0.25, "expected tight bot/right near edge, got ({lrt},{lrb},{lrl},{lrr})");

        // 3. Direct peak_window_edges check with asymmetric adaptive radii
        let coords = Tensor::from_vec(vec![0.05f32, 0.55, 0.75, 0.90], 4, &dev)?;
        let lo_logits = Tensor::from_vec(vec![10.0f32, 0.0, 0.0, 10.0], 4, &dev)?;
        let hi_logits = Tensor::from_vec(vec![10.0f32, 0.0, 0.0, 10.0], 4, &dev)?;
        let (p_lo, p_hi) = SpatialBoxHeadV3::peak_window_edges(&lo_logits, &hi_logits, &coords, 0.75, lrt, lrb, 35.0)?;
        let p_lo_v = p_lo.to_vec1::<f32>()?;
        let p_hi_v = p_hi.to_vec1::<f32>()?;
        assert!(p_lo_v[0] > 0.9, "full-frame lo coordinate 0.05 must not be clipped, got {}", p_lo_v[0]);
        assert!(p_lo_v[3] < 0.02, "lo coordinate 0.90 > peak 0.75 must be suppressed, got {}", p_lo_v[3]);
        assert!(p_hi_v[0] < 1e-4, "hi coordinate 0.05 < peak 0.75 must be suppressed, got {}", p_hi_v[0]);
        assert!(p_hi_v[3] > 0.9, "full-frame hi coordinate 0.90 must dominate, got {}", p_hi_v[3]);
        Ok(())
    }
}
