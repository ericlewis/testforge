//! End-to-end `HerbEmbeddingGemma2` text decision pipeline (`HER-16` M3).
//!
//! Wires:
//! 1. `Eg2PromptRenderer` + SentencePiece `tokenizers::Tokenizer` offset span mapping (`question_spans`,
//!    `option_spans`, canonical `noul` `["false", "true"]` ordering, and ordinal `score` ordering).
//! 2. `Eg2TextModel::forward_with_taps` capturing pre-projection `hidden_size` (`512`) stride-2
//!    layer taps (strictly enforcing **R6** — never tapping post-`embedding_projection` `768`-d outputs)
//!    while keeping `language_model.norm` + `embedding_projection` in `F32` even under `BF16` inference.
//! 3. `HybridSetAttentionHead` (`head.*` from `herb_eg2_heads.safetensors`) + `cal_a`/`cal_b`
//!    temperature calibration (`apply_type_calibrator`) + `softmax_f32`.
//! 4. **R1 safe positive-class resolution:** `resolve_noul_p_true` resolves `p_true` strictly by key
//!    `"true"` in `opt_keys` (never assuming `probs[0]` vs `probs[1]`).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use indexmap::IndexMap;
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokenizers::Tokenizer;

use crate::config::{Eg2BackboneConfig, Eg2BundleFiles, Eg2Config, ModelFiles};
use crate::media::PreprocessedImage;
use crate::model::box_head::BoxPrediction;
use crate::model::eg2_audio::Eg2AudioModel;
use crate::model::eg2_text::Eg2TextModel;
use crate::model::eg2_vision::{splice_eg2_image_embeds, Eg2VisionModel};
use crate::model::head::HybridSetAttentionHead;
use crate::model::omni_v3::{compute_spatial_box_grid, SpatialBoxHeadV3};
use crate::model::span_head::{SpanBilinearHead, SpanHeadConfig};
use crate::model::{apply_type_calibrator, vec_to_cal3};
use crate::render::{
    option_orders, parsed_state, render_value, softmax_f32, Eg2PromptRenderer, Eg2RenderedPrompt,
    MediaContext, OverflowPolicy, PreparedQuestionMeta, SequencePass, QTYPE_CHOICE, QTYPE_NOUL,
    QTYPE_SCORE,
};

/// Input payload for one EG2 typed decision query (`choice`, `score`, or `noul`).
#[derive(Debug, Clone)]
pub struct Eg2DecisionInput<'a> {
    pub state: Option<&'a Value>,
    pub question: &'a str,
    pub options: &'a IndexMap<String, Value>,
    pub kind: &'a str,
}

/// Output probabilities, logits, R1 `p_true`, token spans, and 768-d pooled embedding.
#[derive(Debug, Clone)]
pub struct Eg2DecisionOutput {
    pub opt_keys: Vec<String>,
    pub logits: Vec<f32>,
    pub probs: Vec<f64>,
    /// R1: probability for key `"true"` resolved strictly by slot key (`None` unless `kind == "noul"`).
    pub p_true: Option<f64>,
    pub q_span: (usize, usize),
    pub o_spans: Vec<(usize, usize)>,
    pub q_type_id: usize,
    pub pooled_embedding: Vec<f32>,
}

/// Map EG2 primitive `kind` onto canonical head slot (`0=choice`, `1=score`, `2=noul`).
pub fn parse_eg2_q_type(kind: &str) -> usize {
    match kind.trim().to_ascii_lowercase().as_str() {
        "score" => QTYPE_SCORE,
        "noul" | "boolean" => QTYPE_NOUL,
        _ => QTYPE_CHOICE,
    }
}

/// Resolve `p_true` strictly by matching key `"true"` (case-insensitive) — never by positional index (`R1`).
pub fn resolve_noul_p_true(opt_keys: &[String], probs: &[f64]) -> Option<f64> {
    opt_keys
        .iter()
        .position(|k| k.eq_ignore_ascii_case("true"))
        .and_then(|idx| probs.get(idx).copied())
}

/// Complete E2E `HerbEmbeddingGemma2` text decision pipeline.
pub struct Eg2DecisionPipeline {
    pub eg2_config: Eg2Config,
    pub backbone_config: Eg2BackboneConfig,
    pub text_model: Eg2TextModel,
    pub head: HybridSetAttentionHead,
    pub tokenizer: Tokenizer,
    pub renderer: Eg2PromptRenderer,
    pub selected_indices: Vec<usize>,
    pub cal_a: [f32; 3],
    pub cal_b: [f32; 3],
    pub pad_token_id: u32,
    pub device: Device,
    pub dtype: DType,
}

impl Eg2DecisionPipeline {
    /// Resolve and load a canonical two-tier EG2 bundle directory (with optional `tokenizer.json` override
    /// for dev checkpoints where `tokenizer.json` sits outside `checkpoint/`).
    pub fn load(
        model_ref: &str,
        tokenizer_override: Option<&Path>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let dir = Path::new(model_ref);
        if let Some(tok_path) = tokenizer_override {
            let eg2_cfg_path = dir.join("herb_eg2_config.json");
            let heads_path = dir.join("herb_eg2_heads.safetensors");
            let bb_dir = dir.join("backbone");
            let bb_cfg_path = bb_dir.join("config.json");
            let bb_weights = bb_dir.join("model.safetensors");
            return Self::load_from_paths(
                &eg2_cfg_path,
                &heads_path,
                &bb_cfg_path,
                &[bb_weights],
                tok_path,
                dtype,
                device,
            );
        }
        let files = ModelFiles::resolve(model_ref)?;
        let bundle = files
            .eg2_bundle
            .as_ref()
            .context("ModelFiles::resolve did not return eg2_bundle")?;
        Self::load_from_paths(
            &bundle.herb_eg2_config_path,
            &bundle.heads_safetensors,
            &bundle.backbone_config_path,
            &bundle.backbone_safetensors,
            &files.tokenizer_path,
            dtype,
            device,
        )
    }

    /// Load EG2 pipeline from explicit config, safetensors, and `tokenizer.json` paths.
    pub fn load_from_paths(
        eg2_cfg_path: &Path,
        heads_safetensors: &Path,
        backbone_cfg_path: &Path,
        backbone_safetensors: &[std::path::PathBuf],
        tokenizer_path: &Path,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let eg2_config: Eg2Config = serde_json::from_str(
            &std::fs::read_to_string(eg2_cfg_path)
                .with_context(|| format!("reading {}", eg2_cfg_path.display()))?,
        )
        .context("parsing herb_eg2_config.json")?;
        eg2_config.validate()?;

        let backbone_config: Eg2BackboneConfig = serde_json::from_str(
            &std::fs::read_to_string(backbone_cfg_path)
                .with_context(|| format!("reading {}", backbone_cfg_path.display()))?,
        )
        .context("parsing backbone/config.json")?;

        let text_model = Eg2TextModel::load_from_safetensors(
            &backbone_config.text_config,
            backbone_safetensors,
            dtype,
            device,
        )
        .context("loading Eg2TextModel weights")?;

        let jh_cfg = eg2_config.to_joint_head_config();
        let selected_indices = jh_cfg.selected_indices();
        // SAFETY: read-only memory mapping of local F32 decision head weights.
        let root_head_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&heads_safetensors.to_path_buf()),
                DType::F32,
                device,
            )?
        };
        let head_vb = if root_head_vb.contains_tensor("head.q_proj.weight") {
            root_head_vb.pp("head")
        } else {
            root_head_vb
        };
        let head = HybridSetAttentionHead::load(&jh_cfg, head_vb, device)
            .context("loading EG2 HybridSetAttentionHead")?;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tokenizer_path.display()))?;
        let pad_token_id = backbone_config
            .text_config
            .pad_token_id
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(0);

        let cal_a = vec_to_cal3(&eg2_config.cal_a);
        let cal_b = vec_to_cal3(&eg2_config.cal_b);

        Ok(Self {
            eg2_config,
            backbone_config,
            text_model,
            head,
            tokenizer,
            renderer: Eg2PromptRenderer::default(),
            selected_indices,
            cal_a,
            cal_b,
            pad_token_id,
            device: device.clone(),
            dtype,
        })
    }

    /// Run end-to-end batched text decision scoring returning probabilities, R1 `p_true`, spans, and 768-d embeddings.
    pub fn predict_decisions(
        &self,
        inputs: &[Eg2DecisionInput<'_>],
        calibrate: bool,
    ) -> Result<Vec<Eg2DecisionOutput>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let bsz = inputs.len();
        let mut rendered_list = Vec::with_capacity(bsz);
        let mut raw_ids: Vec<Vec<u32>> = Vec::with_capacity(bsz);
        let mut raw_offsets: Vec<Vec<(usize, usize)>> = Vec::with_capacity(bsz);
        let mut q_types: Vec<usize> = Vec::with_capacity(bsz);
        let mut max_len = 0usize;

        for inp in inputs {
            let rendered = self.renderer.render_prompt(
                inp.state,
                inp.question,
                inp.options,
                inp.kind,
                0,
                0,
            );
            let enc = self
                .tokenizer
                .encode(rendered.full_prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenization error: {e}"))?;
            let ids = enc.get_ids().to_vec();
            let offsets = enc.get_offsets().to_vec();
            max_len = max_len.max(ids.len());
            raw_ids.push(ids);
            raw_offsets.push(offsets);
            q_types.push(parse_eg2_q_type(inp.kind));
            rendered_list.push(rendered);
        }
        if max_len == 0 {
            bail!("Tokenized EG2 prompt batch has max_len == 0");
        }

        let mut flat_ids = Vec::with_capacity(bsz * max_len);
        let mut flat_mask = Vec::with_capacity(bsz * max_len);
        let mut q_spans = Vec::with_capacity(bsz);
        let mut o_spans_list = Vec::with_capacity(bsz);

        for i in 0..bsz {
            let unpadded = raw_ids[i].len();
            flat_ids.extend_from_slice(&raw_ids[i]);
            flat_ids.resize(flat_ids.len() + (max_len - unpadded), self.pad_token_id);

            flat_mask.resize(flat_mask.len() + unpadded, 1_u32);
            flat_mask.resize(flat_mask.len() + (max_len - unpadded), 0_u32);

            let mut padded_off = raw_offsets[i].clone();
            padded_off.resize(max_len, (0, 0));
            let r = &rendered_list[i];
            let (qt, ots) = Eg2PromptRenderer::map_suffix_spans_from_offsets(
                &padded_off,
                max_len,
                r.suffix.len(),
                r.q_char_span,
                &r.opt_char_spans,
            );
            q_spans.push(qt);
            o_spans_list.push(ots);
        }

        let input_ids = Tensor::from_vec(flat_ids, (bsz, max_len), &self.device)?;
        let attn_mask = Tensor::from_vec(flat_mask, (bsz, max_len), &self.device)?;

        // R6: capture strictly pre-projection `text_hidden_size` (`512`) layer outputs.
        let bb_out = self.text_model.forward_with_taps(
            &input_ids,
            Some(&attn_mask),
            Some(&self.selected_indices),
        )?;

        let mut item_taps: Vec<(usize, Vec<Tensor>)> = Vec::with_capacity(bsz);
        for b in 0..bsz {
            let mut per_item = Vec::with_capacity(bb_out.tapped_layers.len());
            for (_layer_idx, layer_tensor) in &bb_out.tapped_layers {
                per_item.push(layer_tensor.narrow(0, b, 1)?.squeeze(0)?.contiguous()?);
            }
            item_taps.push((0, per_item));
        }

        let raw_logits =
            self.head
                .score_tapped_batch(&item_taps, &q_spans, &o_spans_list, &q_types)?;
        let pooled_rows: Vec<Vec<f32>> = bb_out.pooled_embedding.to_vec2()?;

        let mut outputs = Vec::with_capacity(bsz);
        for i in 0..bsz {
            let mut logits = raw_logits[i].clone();
            if calibrate {
                apply_type_calibrator(&mut logits, q_types[i], &self.cal_a, &self.cal_b);
            }
            let probs = softmax_f32(&logits);
            let opt_keys = rendered_list[i].opt_keys.clone();
            let p_true = if q_types[i] == QTYPE_NOUL {
                resolve_noul_p_true(&opt_keys, &probs)
            } else {
                None
            };
            outputs.push(Eg2DecisionOutput {
                opt_keys,
                logits,
                probs,
                p_true,
                q_span: q_spans[i],
                o_spans: o_spans_list[i].clone(),
                q_type_id: q_types[i],
                pooled_embedding: pooled_rows[i].clone(),
            });
        }
        Ok(outputs)
    }
}

/// Unified multimodal `HerbEmbeddingGemma2` serving runtime (`text` 24L + `gemma4_vision` 16L +
/// `gemma4_audio` 12L Conformer + `HybridSetAttentionHead` + `SpatialBoxHeadV3` `k=3`).
pub struct Eg2OmniRuntime {
    pub eg2_config: Eg2Config,
    pub backbone_config: Eg2BackboneConfig,
    pub text_model: Eg2TextModel,
    pub vision_model: Eg2VisionModel,
    pub audio_model: Eg2AudioModel,
    pub head: HybridSetAttentionHead,
    pub box_head: Option<SpatialBoxHeadV3>,
    pub span_head: Option<SpanBilinearHead>,
    pub tokenizer: Tokenizer,
    pub renderer: Eg2PromptRenderer,
    pub selected_indices: Vec<usize>,
    pub cal_a: [f32; 3],
    pub cal_b: [f32; 3],
    pub vision_cal_a: Option<[f32; 3]>,
    pub vision_cal_b: Option<[f32; 3]>,
    pub audio_cal_a: Option<[f32; 3]>,
    pub audio_cal_b: Option<[f32; 3]>,
    pub omni_cal_a: Option<[f32; 3]>,
    pub omni_cal_b: Option<[f32; 3]>,
    pub boi_token: String,
    pub eoi_token: String,
    pub boa_token: String,
    pub eoa_token: String,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub image_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
    pub audio_token_id: u32,
    pub pad_token_id: u32,
    pub vision_encode_count: AtomicUsize,
    pub audio_encode_count: AtomicUsize,
    pub device: Device,
    pub dtype: DType,
}

impl Eg2OmniRuntime {
    pub fn load_from_bundle(
        bundle: &Eg2BundleFiles,
        tokenizer_path: &Path,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let eg2_config: Eg2Config = serde_json::from_str(
            &std::fs::read_to_string(&bundle.herb_eg2_config_path)
                .with_context(|| format!("reading {}", bundle.herb_eg2_config_path.display()))?,
        )
        .context("parsing herb_eg2_config.json")?;
        let backbone_config: Eg2BackboneConfig = serde_json::from_str(
            &std::fs::read_to_string(&bundle.backbone_config_path)
                .with_context(|| format!("reading {}", bundle.backbone_config_path.display()))?,
        )
        .context("parsing backbone/config.json")?;

        // SAFETY: read-only memory mapping of local safetensors weights.
        let trunk_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&bundle.backbone_safetensors, dtype, device)?
        };
        let f32_vb = if dtype == DType::F32 {
            None
        } else {
            // SAFETY: secondary mmap view strictly for F32 norm + embedding_projection.
            Some(unsafe {
                VarBuilder::from_mmaped_safetensors(
                    &bundle.backbone_safetensors,
                    DType::F32,
                    device,
                )?
            })
        };
        // SAFETY: read-only memory mapping of local F32 decision + box head weights.
        let root_head_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&bundle.heads_safetensors),
                DType::F32,
                device,
            )?
        };
        Self::load_from_varbuilder(
            eg2_config,
            backbone_config,
            trunk_vb,
            f32_vb,
            root_head_vb,
            tokenizer_path,
            dtype,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_varbuilder(
        eg2_config: Eg2Config,
        backbone_config: Eg2BackboneConfig,
        trunk_vb: VarBuilder,
        f32_vb: Option<VarBuilder>,
        root_head_vb: VarBuilder,
        tokenizer_path: &Path,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        eg2_config.validate()?;

        let text_model =
            Eg2TextModel::load_with_f32_head_proj(&backbone_config.text_config, trunk_vb.clone(), f32_vb)
                .context("loading Eg2TextModel")?;
        let vision_model = Eg2VisionModel::load(
            &backbone_config.vision_config,
            backbone_config.text_config.hidden_size,
            trunk_vb.clone(),
        )
        .context("loading Eg2VisionModel")?;
        let audio_model = Eg2AudioModel::load(
            &backbone_config.audio_config,
            backbone_config.text_config.hidden_size,
            trunk_vb,
        )
        .context("loading Eg2AudioModel")?;

        let jh_cfg = eg2_config.to_joint_head_config();
        let selected_indices = jh_cfg.selected_indices();
        let head_vb = if root_head_vb.contains_tensor("head.q_proj.weight") {
            root_head_vb.pp("head")
        } else {
            root_head_vb.clone()
        };
        let head = HybridSetAttentionHead::load(&jh_cfg, head_vb, device)
            .context("loading EG2 HybridSetAttentionHead")?;

        let box_head = if eg2_config.has_box_head && root_head_vb.contains_tensor("box_head.ctx_proj.1.weight") {
            Some(
                SpatialBoxHeadV3::load(
                    backbone_config.vision_config.hidden_size,
                    backbone_config.text_config.hidden_size,
                    eg2_config.box_head_dim,
                    root_head_vb.pp("box_head"),
                )
                .context("loading EG2 SpatialBoxHeadV3")?,
            )
        } else {
            None
        };

        let span_head = if root_head_vb.contains_tensor("span_head.start_proj.weight") {
            let span_cfg = SpanHeadConfig {
                hidden_size: eg2_config.text_hidden_size,
                proj_dim: eg2_config.span_proj_dim.max(1),
                max_span_tokens: eg2_config.span_max_tokens.max(1),
                cal_span_t: 1.0,
                label_scale: 10.0,
            };
            Some(
                SpanBilinearHead::load(&span_cfg, root_head_vb.pp("span_head"))
                    .context("loading EG2 SpanBilinearHead")?,
            )
        } else {
            None
        };

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tokenizer_path.display()))?;
        let boi_token_id = backbone_config.boi_token_id.unwrap_or(255_999);
        let eoi_token_id = backbone_config.eoi_token_id.unwrap_or(258_882);
        let image_token_id = backbone_config.image_token_id.unwrap_or(258_880);
        let boa_token_id = backbone_config.boa_token_id.unwrap_or(256_000);
        let eoa_token_id = backbone_config.eoa_token_id.unwrap_or(258_883);
        let audio_token_id = backbone_config.audio_token_id.unwrap_or(258_881);
        let pad_token_id = backbone_config
            .text_config
            .pad_token_id
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(0);

        let resolve_tok = |id: u32, fallback: &str| -> String {
            tokenizer
                .id_to_token(id)
                .unwrap_or_else(|| fallback.to_string())
        };

        let cal_a = vec_to_cal3(&eg2_config.cal_a);
        let cal_b = vec_to_cal3(&eg2_config.cal_b);
        let vision_cal_a = eg2_config.vision_cal_a.as_deref().map(vec_to_cal3);
        let vision_cal_b = eg2_config.vision_cal_b.as_deref().map(vec_to_cal3);
        let audio_cal_a = eg2_config.audio_cal_a.as_deref().map(vec_to_cal3);
        let audio_cal_b = eg2_config.audio_cal_b.as_deref().map(vec_to_cal3);
        let omni_cal_a = eg2_config.omni_cal_a.as_deref().map(vec_to_cal3);
        let omni_cal_b = eg2_config.omni_cal_b.as_deref().map(vec_to_cal3);

        Ok(Self {
            eg2_config,
            backbone_config,
            text_model,
            vision_model,
            audio_model,
            head,
            box_head,
            span_head,
            boi_token: resolve_tok(boi_token_id, "<|image>"),
            eoi_token: resolve_tok(eoi_token_id, "<image|>"),
            boa_token: resolve_tok(boa_token_id, "<|audio>"),
            eoa_token: resolve_tok(eoa_token_id, "<audio|>"),
            tokenizer,
            renderer: Eg2PromptRenderer::default(),
            selected_indices,
            cal_a,
            cal_b,
            vision_cal_a,
            vision_cal_b,
            audio_cal_a,
            audio_cal_b,
            omni_cal_a,
            omni_cal_b,
            boi_token_id,
            eoi_token_id,
            image_token_id,
            boa_token_id,
            eoa_token_id,
            audio_token_id,
            pad_token_id,
            vision_encode_count: AtomicUsize::new(0),
            audio_encode_count: AtomicUsize::new(0),
            device: device.clone(),
            dtype,
        })
    }

    pub fn vision_encode_count(&self) -> usize {
        self.vision_encode_count.load(Ordering::Relaxed)
    }

    pub fn audio_encode_count(&self) -> usize {
        self.audio_encode_count.load(Ordering::Relaxed)
    }

    pub fn num_layers(&self) -> usize {
        self.text_model.layers.len()
    }

    pub fn resolve_modality_calibrator(&self, use_vision: bool, use_audio: bool) -> ([f32; 3], [f32; 3]) {
        let pair = |ma: Option<[f32; 3]>, mb: Option<[f32; 3]>| -> ([f32; 3], [f32; 3]) {
            if let Some(a) = ma {
                (a, mb.unwrap_or([0.0; 3]))
            } else if let Some(b) = mb {
                (self.cal_a, b)
            } else {
                (self.cal_a, self.cal_b)
            }
        };
        if use_vision && use_audio {
            pair(self.omni_cal_a, self.omni_cal_b)
        } else if use_audio {
            pair(self.audio_cal_a, self.audio_cal_b)
        } else if use_vision {
            pair(self.vision_cal_a, self.vision_cal_b)
        } else {
            (self.cal_a, self.cal_b)
        }
    }

    fn apply_pass_calibrator(&self, logits: &mut [f32], q_type_id: usize, pass: &SequencePass) {
        let (ca, cb) = self.resolve_modality_calibrator(pass.use_vision(), pass.use_audio());
        apply_type_calibrator(logits, q_type_id, &ca, &cb);
    }

    pub fn max_pos(&self) -> usize {
        self.backbone_config
            .text_config
            .max_position_embeddings
            .clamp(1024, 32768)
    }

    /// Run bidirectional EG2 text trunk and capture R6 pre-projection `language_model.layers[-1]`
    /// hidden states `[1, L, text_hidden_size]` (never post-`embedding_projection` `768`-d outputs)
    /// for optional `HER-28` [`SpanBilinearHead`] scoring.
    pub fn forward_span_hidden(&self, ids: &[u32]) -> Result<Tensor> {
        if ids.is_empty() {
            bail!("Eg2OmniRuntime::forward_span_hidden requires non-empty input_ids");
        }
        let last_layer_idx = self
            .text_model
            .layers
            .len()
            .checked_sub(1)
            .context("EG2 text model has 0 layers")?;
        let ids_t = Tensor::from_slice(ids, (1, ids.len()), &self.device)?;
        let out = self
            .text_model
            .forward_with_taps(&ids_t, None, Some(&[last_layer_idx]))?;
        Ok(out.last_layer_hidden_states)
    }

    pub fn encode_media_batch(
        &self,
        jobs: &[(&[PreprocessedImage], &[(Vec<f32>, usize, usize)])],
    ) -> Result<Vec<Option<Arc<MediaContext>>>> {
        let mut results = Vec::with_capacity(jobs.len());
        let patch_dim = {
            let p = self.backbone_config.vision_config.patch_size_or_default();
            3 * p * p
        };
        let k = self.backbone_config.vision_config.pooling_kernel_size.max(1);

        for &(imgs, auds) in jobs {
            if imgs.is_empty() && auds.is_empty() {
                results.push(None);
                continue;
            }
            let mut vis_grids = Vec::with_capacity(imgs.len());
            let mut vis_proj_shapes = Vec::with_capacity(imgs.len());
            let mut eg2_image_embeds = Vec::with_capacity(imgs.len());

            for im in imgs {
                let n_patches = im.hp * im.wp;
                let pv = Tensor::from_vec(
                    im.patches.clone(),
                    (1, n_patches, patch_dim),
                    &self.device,
                )?;
                let mut pos_flat = Vec::with_capacity(n_patches * 2);
                for y in 0..im.hp {
                    for x in 0..im.wp {
                        pos_flat.push(x as i64);
                        pos_flat.push(y as i64);
                    }
                }
                let pos_ids = Tensor::from_vec(pos_flat, (1, n_patches, 2), &self.device)?;
                self.vision_encode_count.fetch_add(1, Ordering::Relaxed);
                let vis_out = self.vision_model.forward_patches(&pv, &pos_ids)?;
                let grid = *vis_out.grids.first().context("empty EG2 vision output")?;
                let pre = vis_out
                    .pre_pool_patches
                    .into_iter()
                    .next()
                    .context("missing EG2 pre_pool_patches")?;
                let proj = vis_out
                    .projected_vision_embeds
                    .into_iter()
                    .next()
                    .context("missing EG2 projected_vision_embeds")?;
                let _ = compute_spatial_box_grid(im.hp, im.wp, k)?;
                vis_grids.push((pre, grid.hp, grid.wp));
                vis_proj_shapes.push((grid.hg, grid.wg, grid.pooled_token_count()));
                eg2_image_embeds.push(proj);
            }

            let mut eg2_audio_embeds = Vec::with_capacity(auds.len());
            for (mel, t_mel, valid_frames) in auds {
                let n_mels = if *t_mel > 0 { mel.len() / *t_mel } else { 128 };
                let feat = Tensor::from_vec(mel.clone(), (1, *t_mel, n_mels), &self.device)?;
                let mask_row: Vec<bool> = (0..*t_mel).map(|i| i < *valid_frames).collect();
                self.audio_encode_count.fetch_add(1, Ordering::Relaxed);
                let a_out = self.audio_model.forward_features(&feat, Some(&[mask_row]))?;
                let emb = a_out
                    .valid_audio_embeds
                    .into_iter()
                    .next()
                    .context("missing EG2 valid_audio_embeds")?;
                eg2_audio_embeds.push(emb);
            }

            results.push(Some(Arc::new(MediaContext {
                prefix: None,
                prefix_len: 0,
                vis_grids: (!vis_grids.is_empty()).then_some(vis_grids),
                vis_proj_shapes: (!vis_proj_shapes.is_empty()).then_some(vis_proj_shapes),
                vis_pooled: None,
                box_static_feats: Arc::new(std::sync::OnceLock::new()),
                aud_seq: None,
                eg2_image_embeds,
                eg2_audio_embeds,
                use_vision: !imgs.is_empty(),
                use_audio: !auds.is_empty(),
            })));
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_one_pass(
        &self,
        state: Option<&Value>,
        question: &str,
        opt_pairs: &[(String, String)],
        q_type_id: usize,
        seq_limit: usize,
        on_overflow: OverflowPolicy,
        media_ctx: Option<Arc<MediaContext>>,
    ) -> Result<(SequencePass, bool, usize)> {
        let img_counts: Vec<usize> = media_ctx
            .as_ref()
            .map(|m| m.eg2_image_embeds.iter().map(|t| t.dim(0).unwrap_or(0)).collect())
            .unwrap_or_default();
        let aud_counts: Vec<usize> = media_ctx
            .as_ref()
            .map(|m| m.eg2_audio_embeds.iter().map(|t| t.dim(0).unwrap_or(0)).collect())
            .unwrap_or_default();

        let render_and_encode = |st: Option<&Value>| -> Result<(Eg2RenderedPrompt, Vec<u32>, Vec<(usize, usize)>)> {
            let rendered = self.renderer.render_prompt_with_pairs(
                st,
                question,
                opt_pairs,
                img_counts.len(),
                aud_counts.len(),
            );
            let expanded = self.renderer.expand_with_media(
                &rendered,
                &img_counts,
                &aud_counts,
                &self.boi_token,
                &self.eoi_token,
                &self.boa_token,
                &self.eoa_token,
            );
            let enc = self
                .tokenizer
                .encode(expanded.full_prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("EG2 tokenization failed: {e}"))?;
            let ids = enc.get_ids().to_vec();
            let offsets = enc.get_offsets().to_vec();
            Ok((expanded, ids, offsets))
        };

        let (mut expanded, mut ids, mut offsets) = render_and_encode(state)?;
        let mut truncated = false;
        let mut dropped_state_tokens = 0usize;

        if ids.len() > seq_limit {
            if on_overflow == OverflowPolicy::Error {
                bail!(
                    "Input ({} tokens) exceeds max_seq_len={seq_limit} with on_overflow='error'.",
                    ids.len()
                );
            }
            let full_len = ids.len();
            let state_text = state
                .filter(|v| !v.is_null())
                .map(render_value)
                .unwrap_or_default();
            if state_text.trim().is_empty() {
                bail!(
                    "Question/options/media ({full_len} tokens) exceed max_seq_len={seq_limit}."
                );
            }
            let (e_exp, e_ids, e_off) = render_and_encode(None)?;
            if e_ids.len() > seq_limit {
                bail!(
                    "Question/options/media ({} tokens) exceed max_seq_len={seq_limit}.",
                    e_ids.len()
                );
            }
            let chars: Vec<char> = state_text.chars().collect();
            let mut lo = 0usize;
            let mut hi = chars.len();
            let mut best = (e_exp, e_ids, e_off);
            while lo <= hi {
                let mid = (lo + hi) / 2;
                let cand: String = chars[..mid].iter().collect();
                let val = Value::String(cand);
                let (c_exp, c_ids, c_off) = render_and_encode(Some(&val))?;
                if c_ids.len() <= seq_limit {
                    best = (c_exp, c_ids, c_off);
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            expanded = best.0;
            ids = best.1;
            offsets = best.2;
            truncated = true;
            dropped_state_tokens = full_len.saturating_sub(ids.len());
        }

        let (q_span, o_spans) = Eg2PromptRenderer::map_suffix_spans_from_offsets(
            &offsets,
            ids.len(),
            expanded.suffix.len(),
            expanded.q_char_span,
            &expanded.opt_char_spans,
        );
        let unpadded_len = ids.len();
        Ok((
            SequencePass {
                input_ids: ids,
                q_span,
                o_spans,
                q_type_id,
                unpadded_len,
                truncated,
                dropped_state_tokens,
                media: media_ctx,
                raw_q_ids: None,
                raw_o_ids: None,
                adapter: None,
            },
            truncated,
            dropped_state_tokens,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_noul_passes(
        &self,
        state: &Value,
        instructions: Option<&Value>,
        criteria_true: Option<&Value>,
        criteria_false: Option<&Value>,
        seq_limit: usize,
        on_overflow: OverflowPolicy,
        media_ctx: Option<Arc<MediaContext>>,
    ) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
        let q_text = instructions
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let t_str = criteria_true
            .filter(|v| !v.is_null())
            .map(render_value)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "The proposition is true or the answer is yes.".to_string());
        let f_str = criteria_false
            .filter(|v| !v.is_null())
            .map(render_value)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "The proposition is false or the answer is no.".to_string());
        // Canonical EG2 order: ["false", "true"] — meta carries option_keys so R1 key lookup holds.
        let pairs = vec![
            ("false".to_string(), f_str),
            ("true".to_string(), t_str),
        ];
        let option_keys = vec!["false".to_string(), "true".to_string()];
        let (pass, truncated, dropped) = self.build_one_pass(
            Some(state),
            &q_text,
            &pairs,
            QTYPE_NOUL,
            seq_limit,
            on_overflow,
            media_ctx,
        )?;
        let input_tokens = pass.unpadded_len;
        let meta = PreparedQuestionMeta::Eg2Noul {
            option_keys,
            input_tokens,
            truncated,
            dropped_state_tokens: dropped,
        };
        Ok((meta, vec![pass]))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_choice_passes(
        &self,
        state: &Value,
        instructions: Option<&Value>,
        criteria: &IndexMap<String, Option<Value>>,
        orders: usize,
        seq_limit: usize,
        on_overflow: OverflowPolicy,
        media_ctx: Option<Arc<MediaContext>>,
    ) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
        if criteria.is_empty() {
            bail!("Choice question must define at least 1 criterion.");
        }
        let q_text = instructions
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let mut sorted: Vec<(String, String)> = criteria
            .iter()
            .map(|(k, v)| {
                let val_s = v
                    .as_ref()
                    .filter(|vv| !vv.is_null())
                    .map(render_value)
                    .unwrap_or_else(|| k.clone());
                (k.clone(), val_s)
            })
            .collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let orig_keys: Vec<String> = sorted.iter().map(|(k, _)| k.clone()).collect();
        let perms = option_orders(sorted.len(), orders);

        let mut perm_key_lists = Vec::with_capacity(perms.len());
        let mut passes = Vec::with_capacity(perms.len());
        let mut max_tokens = 0usize;
        let mut any_trunc = false;
        let mut max_dropped = 0usize;

        for perm in perms {
            let p_pairs: Vec<(String, String)> = perm.iter().map(|&i| sorted[i].clone()).collect();
            let p_keys: Vec<String> = p_pairs.iter().map(|(k, _)| k.clone()).collect();
            let (pass, trunc, drop_cnt) = self.build_one_pass(
                Some(state),
                &q_text,
                &p_pairs,
                QTYPE_CHOICE,
                seq_limit,
                on_overflow,
                media_ctx.clone(),
            )?;
            max_tokens = max_tokens.max(pass.unpadded_len);
            any_trunc |= trunc;
            max_dropped = max_dropped.max(drop_cnt);
            perm_key_lists.push(p_keys);
            passes.push(pass);
        }

        let meta = PreparedQuestionMeta::Choice {
            orig_keys,
            perm_key_lists,
            input_tokens: max_tokens,
            truncated: any_trunc,
            dropped_state_tokens: max_dropped,
        };
        Ok((meta, passes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_score_passes(
        &self,
        state: &Value,
        instructions: Option<&Value>,
        criteria: &[Value],
        seq_limit: usize,
        on_overflow: OverflowPolicy,
        media_ctx: Option<Arc<MediaContext>>,
    ) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
        if criteria.is_empty() {
            bail!("Score question must define at least 1 level.");
        }
        let q_text = instructions
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let mut keys = Vec::with_capacity(criteria.len());
        let mut pairs = Vec::with_capacity(criteria.len());
        let mut legend = IndexMap::new();
        for (i, v) in criteria.iter().enumerate() {
            let k = i.to_string();
            let val_s = render_value(v);
            keys.push(k.clone());
            pairs.push((k.clone(), val_s));
            legend.insert(k, v.clone());
        }
        let (pass, truncated, dropped) = self.build_one_pass(
            Some(state),
            &q_text,
            &pairs,
            QTYPE_SCORE,
            seq_limit,
            on_overflow,
            media_ctx,
        )?;
        let input_tokens = pass.unpadded_len;
        let meta = PreparedQuestionMeta::Score {
            keys,
            legend,
            input_tokens,
            truncated,
            dropped_state_tokens: dropped,
        };
        Ok((meta, vec![pass]))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_score_passes_from_map(
        &self,
        state: &Value,
        instructions: Option<&Value>,
        criteria: &IndexMap<String, Option<Value>>,
        seq_limit: usize,
        on_overflow: OverflowPolicy,
        media_ctx: Option<Arc<MediaContext>>,
    ) -> Result<(PreparedQuestionMeta, Vec<SequencePass>)> {
        if criteria.is_empty() {
            bail!("Score question must define at least 1 level.");
        }
        let q_text = instructions
            .filter(|v| !v.is_null())
            .map(render_value)
            .unwrap_or_default();
        let mut keys = Vec::with_capacity(criteria.len());
        let mut pairs = Vec::with_capacity(criteria.len());
        let mut legend = IndexMap::new();
        for (k, v) in criteria {
            let val_s = v
                .as_ref()
                .filter(|vv| !vv.is_null())
                .map(render_value)
                .unwrap_or_else(|| k.clone());
            keys.push(k.clone());
            pairs.push((k.clone(), val_s));
            legend.insert(k.clone(), v.clone().unwrap_or(Value::Null));
        }
        let (pass, truncated, dropped) = self.build_one_pass(
            Some(state),
            &q_text,
            &pairs,
            QTYPE_SCORE,
            seq_limit,
            on_overflow,
            media_ctx,
        )?;
        let input_tokens = pass.unpadded_len;
        let meta = PreparedQuestionMeta::Score {
            keys,
            legend,
            input_tokens,
            truncated,
            dropped_state_tokens: dropped,
        };
        Ok((meta, vec![pass]))
    }

    pub fn score_batch(&self, passes: &[SequencePass], calibrate: bool) -> Result<Vec<Vec<f32>>> {
        if passes.is_empty() {
            return Ok(Vec::new());
        }
        let bsz = passes.len();
        let max_len = passes.iter().map(|p| p.input_ids.len()).max().unwrap_or(0);
        if max_len == 0 {
            bail!("Empty SequencePass batch for Eg2OmniRuntime");
        }
        let h = self.text_model.config.hidden_size;

        let mut q_spans = Vec::with_capacity(bsz);
        let mut o_spans_list = Vec::with_capacity(bsz);
        let mut q_types = Vec::with_capacity(bsz);
        for p in passes {
            q_spans.push(p.q_span);
            o_spans_list.push(p.o_spans.clone());
            q_types.push(p.q_type_id);
        }

        let all_text_only = passes.iter().all(|p| p.media.is_none());
        if all_text_only {
            let clean_ids: Vec<Vec<u32>> = passes
                .iter()
                .map(|p| {
                    p.input_ids
                        .iter()
                        .map(|&id| {
                            if id == self.image_token_id || id == self.audio_token_id {
                                self.pad_token_id
                            } else {
                                id
                            }
                        })
                        .collect()
                })
                .collect();

            let shared_state_enabled = std::env::var("HERB_EG2_SHARED_STATE")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
                .unwrap_or(false);
            let shared_max_len = std::env::var("HERB_EG2_SHARED_STATE_MAX_LEN")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1024);

            let packed = if shared_state_enabled && bsz >= 2 {
                let earliest_span = q_spans
                    .iter()
                    .map(|&(s, _)| s)
                    .chain(o_spans_list.iter().flatten().map(|&(s, _)| s))
                    .min()
                    .unwrap_or(0);
                let min_len = clean_ids
                    .iter()
                    .map(|v| v.len().saturating_sub(1))
                    .min()
                    .unwrap_or(0)
                    .min(earliest_span);
                let mut lcp = 0usize;
                while lcp < min_len
                    && clean_ids.iter().all(|v| v[lcp] == clean_ids[0][lcp])
                {
                    lcp += 1;
                }
                let total_shared_len =
                    lcp + clean_ids.iter().map(|v| v.len().saturating_sub(lcp)).sum::<usize>();
                if lcp >= 16 && total_shared_len <= shared_max_len {
                    let prefix = &clean_ids[0][..lcp];
                    let suffixes: Vec<&[u32]> = clean_ids.iter().map(|v| &v[lcp..]).collect();
                    self.text_model.forward_shared_state_packed(
                        prefix,
                        &suffixes,
                        &self.selected_indices,
                    )?
                } else {
                    let slices: Vec<&[u32]> = clean_ids.iter().map(Vec::as_slice).collect();
                    self.text_model
                        .forward_text_ids_packed(&slices, &self.selected_indices)?
                }
            } else {
                let slices: Vec<&[u32]> = clean_ids.iter().map(Vec::as_slice).collect();
                self.text_model
                    .forward_text_ids_packed(&slices, &self.selected_indices)?
            };

            let mut raw_logits =
                self.head
                    .score_packed_batch(&packed, &q_spans, &o_spans_list, &q_types)?;
            if calibrate {
                for (i, logits) in raw_logits.iter_mut().enumerate() {
                    self.apply_pass_calibrator(logits, q_types[i], &passes[i]);
                }
            }
            return Ok(raw_logits);
        }

        let mut flat_mask = Vec::with_capacity(bsz * max_len);
        let mut item_embeds = Vec::with_capacity(bsz);
        for p in passes {
            let l_i = p.input_ids.len();
            let llm_ids: Vec<u32> = p
                .input_ids
                .iter()
                .map(|&id| {
                    if id == self.image_token_id || id == self.audio_token_id {
                        self.pad_token_id
                    } else {
                        id
                    }
                })
                .collect();
            let id_t = Tensor::from_vec(llm_ids, (1, l_i), &self.device)?;
            let mut emb = self.text_model.embed_tokens_scaled(&id_t)?;
            if let Some(ref m) = p.media {
                let non_empty_imgs: Vec<Tensor> = m
                    .eg2_image_embeds
                    .iter()
                    .filter(|t| t.dim(0).unwrap_or(0) > 0)
                    .cloned()
                    .collect();
                if !non_empty_imgs.is_empty() {
                    let (spliced, _) = splice_eg2_image_embeds(
                        &emb,
                        &p.input_ids,
                        self.image_token_id,
                        &non_empty_imgs,
                    )?;
                    emb = spliced;
                }
                let non_empty_auds: Vec<Tensor> = m
                    .eg2_audio_embeds
                    .iter()
                    .filter(|t| t.dim(0).unwrap_or(0) > 0)
                    .cloned()
                    .collect();
                if !non_empty_auds.is_empty() {
                    let (spliced, _) = splice_eg2_image_embeds(
                        &emb,
                        &p.input_ids,
                        self.audio_token_id,
                        &non_empty_auds,
                    )?;
                    emb = spliced;
                }
            }
            if l_i < max_len {
                let pad = Tensor::zeros((1, max_len - l_i, h), emb.dtype(), &self.device)?;
                emb = Tensor::cat(&[&emb, &pad], 1)?;
            }
            item_embeds.push(emb.squeeze(0)?);

            flat_mask.resize(flat_mask.len() + l_i, 1_u32);
            flat_mask.resize(flat_mask.len() + (max_len - l_i), 0_u32);
        }
        let batch_embeds = Tensor::stack(&item_embeds, 0)?;
        let mask_u32 = Tensor::from_vec(flat_mask, (bsz, max_len), &self.device)?;
        let has_padding = passes.iter().any(|p| p.input_ids.len() < max_len);
        let mask_opt = if has_padding { Some(&mask_u32) } else { None };

        // R6: strictly tap H=512 pre-projection layer outputs.
        let bb_out = self.text_model.forward_embeds_with_taps(
            &batch_embeds,
            mask_opt,
            Some(&self.selected_indices),
        )?;

        let mut item_taps: Vec<(usize, Vec<Tensor>)> = Vec::with_capacity(bsz);
        for b in 0..bsz {
            let mut per_item = Vec::with_capacity(bb_out.tapped_layers.len());
            for (_layer_idx, layer_tensor) in &bb_out.tapped_layers {
                per_item.push(layer_tensor.narrow(0, b, 1)?.squeeze(0)?.contiguous()?);
            }
            item_taps.push((0, per_item));
        }

        let mut raw_logits =
            self.head
                .score_tapped_batch(&item_taps, &q_spans, &o_spans_list, &q_types)?;
        if calibrate {
            for (i, logits) in raw_logits.iter_mut().enumerate() {
                self.apply_pass_calibrator(logits, q_types[i], &passes[i]);
            }
        }
        Ok(raw_logits)
    }

    pub fn predict_box_batch(
        &self,
        state: &Value,
        questions: &[Value],
        medias: &[Arc<MediaContext>],
        parse_json_state: bool,
    ) -> Result<Vec<BoxPrediction>> {
        let box_head = self
            .box_head
            .as_ref()
            .context("SpatialBoxHeadV3 is not loaded on this EG2 bundle")?;
        if questions.len() != medias.len() {
            bail!(
                "EG2 box batch length mismatch: {} questions vs {} medias",
                questions.len(),
                medias.len()
            );
        }
        let parsed = parsed_state(state, parse_json_state);
        let state_str = if parsed.is_null() {
            String::new()
        } else {
            render_value(&parsed).trim().to_string()
        };
        let k = self.backbone_config.vision_config.pooling_kernel_size.max(1);
        let last_layer = self.text_model.layers.len().saturating_sub(1);

        let mut preds = Vec::with_capacity(questions.len());
        for (q_val, media) in questions.iter().zip(medias.iter()) {
            let vis_grids = media
                .vis_grids
                .as_ref()
                .context("MediaContext missing vis_grids for EG2 box")?;
            let vis_proj_shapes = media
                .vis_proj_shapes
                .as_ref()
                .context("MediaContext missing vis_proj_shapes for EG2 box")?;
            if vis_grids.is_empty()
                || vis_grids.len() != vis_proj_shapes.len()
                || media.eg2_image_embeds.len() != vis_grids.len()
            {
                bail!("Incomplete vision tensors in MediaContext for EG2 box");
            }

            let inst_raw = render_value(q_val);
            let inst_clean = if inst_raw.trim().is_empty() {
                "Locate target.".to_string()
            } else {
                inst_raw.trim().to_string()
            };

            let mut parts = vec![format!("Target scene: {}", self.renderer.image_token)];
            for _ in 1..media.eg2_image_embeds.len() {
                parts.push(format!("Reference exemplar: {}", self.renderer.image_token));
            }
            if !state_str.is_empty() {
                parts.push(state_str.clone());
            }
            let prefix = parts.join("\n");
            let suffix = format!("\nQuestion: {inst_clean}");
            let q_c_span = ("\nQuestion: ".len(), suffix.len());
            let base_prompt = Eg2RenderedPrompt {
                full_prompt: format!("{prefix}{suffix}"),
                suffix,
                q_char_span: q_c_span,
                opt_char_spans: Vec::new(),
                opt_keys: Vec::new(),
            };
            let img_counts: Vec<usize> = vis_proj_shapes.iter().map(|s| s.2).collect();
            let expanded = self.renderer.expand_with_media(
                &base_prompt,
                &img_counts,
                &[],
                &self.boi_token,
                &self.eoi_token,
                &self.boa_token,
                &self.eoa_token,
            );

            let enc = self
                .tokenizer
                .encode(expanded.full_prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("EG2 box tokenization failed: {e}"))?;
            let ids = enc.get_ids().to_vec();
            let offsets = enc.get_offsets().to_vec();
            let (q_span, _) = Eg2PromptRenderer::map_suffix_spans_from_offsets(
                &offsets,
                ids.len(),
                expanded.suffix.len(),
                expanded.q_char_span,
                &[],
            );

            let llm_ids: Vec<u32> = ids
                .iter()
                .map(|&id| {
                    if id == self.image_token_id {
                        self.pad_token_id
                    } else {
                        id
                    }
                })
                .collect();
            let id_t = Tensor::from_vec(llm_ids, (1, ids.len()), &self.device)?;
            let base_emb = self.text_model.embed_tokens_scaled(&id_t)?;
            let (spliced, img_spans) = splice_eg2_image_embeds(
                &base_emb,
                &ids,
                self.image_token_id,
                &media.eg2_image_embeds,
            )?;
            let (img0_s, img0_e) = *img_spans.first().context("Missing scene image span")?;
            let scene_grid = compute_spatial_box_grid(vis_grids[0].1, vis_grids[0].2, k)?;
            scene_grid.validate_contextual_len("scene", img0_e - img0_s)?;

            let text_out =
                self.text_model
                    .forward_embeds_with_taps(&spliced, None, Some(&[last_layer]))?;
            let last_hs = text_out.last_layer_hidden_states.i(0)?;
            let ctx_vis = last_hs.narrow(0, img0_s, scene_grid.pooled_token_count())?.contiguous()?;
            let q_summary = if q_span.1 > q_span.0 {
                Some(last_hs.narrow(0, q_span.0, q_span.1 - q_span.0)?.contiguous()?)
            } else {
                None
            };

            let ref_pairs: Vec<(&Tensor, usize, usize)> = vis_grids[1..]
                .iter()
                .map(|(t, h, w)| (t, *h, *w))
                .collect();
            let peak_windowed = !ref_pairs.is_empty();
            let pred = box_head.forward_single_with_ref_grids(
                &ctx_vis,
                scene_grid.hg,
                scene_grid.wg,
                &vis_grids[0].0,
                scene_grid.hp,
                scene_grid.wp,
                q_summary.as_ref(),
                peak_windowed,
                (!ref_pairs.is_empty()).then_some(ref_pairs.as_slice()),
            )?;
            let tlbr = pred.box_tlbr();
            preds.push(BoxPrediction {
                top: tlbr[0],
                left: tlbr[1],
                bottom: tlbr[2],
                right: tlbr[3],
                confidence: pred.confidence,
                input_tokens: ids.len(),
            });
        }
        Ok(preds)
    }
}

#[cfg(test)]
pub(crate) fn write_synthetic_eg2_full_bundle(dir: &Path) -> Result<()> {
    write_synthetic_eg2_full_bundle_with_opts(dir, false, false)
}

#[cfg(test)]
pub(crate) struct SyntheticEg2TextShape {
    pub num_layers: usize,
    pub head_width: usize,
    pub sab_heads: usize,
    pub sab_ffn: usize,
    pub scalar_mix_stride: usize,
    pub per_type_scalar_mix: bool,
    pub sliding_window: usize,
    pub full_from_layer: Option<usize>,
    pub post_norm_scale: f32,
}

#[cfg(test)]
impl Default for SyntheticEg2TextShape {
    fn default() -> Self {
        Self {
            num_layers: 2,
            head_width: 24,
            sab_heads: 4,
            sab_ffn: 48,
            scalar_mix_stride: 1,
            per_type_scalar_mix: false,
            sliding_window: 4,
            full_from_layer: None,
            post_norm_scale: 1.0,
        }
    }
}

#[cfg(test)]
impl SyntheticEg2TextShape {
    fn is_wide_kv_layer(&self, idx: usize) -> bool {
        if self.num_layers == 2 {
            idx == 1
        } else if self.scalar_mix_stride > 1 {
            idx % self.scalar_mix_stride == self.scalar_mix_stride - 1
        } else {
            false
        }
    }

    fn is_full_attention(&self, idx: usize) -> bool {
        self.full_from_layer.is_some_and(|start| idx >= start)
            || self.is_wide_kv_layer(idx)
            || idx + 1 == self.num_layers
    }

    fn selected_count(&self) -> usize {
        if self.scalar_mix_stride <= 1 {
            self.num_layers
        } else {
            (0..self.num_layers)
                .filter(|&i| i % self.scalar_mix_stride == self.scalar_mix_stride - 1)
                .count()
        }
    }
}

#[cfg(test)]
pub(crate) fn write_synthetic_eg2_full_bundle_with_opts(
    dir: &Path,
    include_span_head: bool,
    use_metaspace_sp: bool,
) -> Result<()> {
    write_synthetic_eg2_full_bundle_custom(
        dir,
        include_span_head,
        use_metaspace_sp,
        SyntheticEg2TextShape::default(),
    )
}

#[cfg(test)]
pub(crate) fn write_synthetic_eg2_full_bundle_custom(
    dir: &Path,
    include_span_head: bool,
    use_metaspace_sp: bool,
    shape: SyntheticEg2TextShape,
) -> Result<()> {
    use std::collections::HashMap;
    let dev = Device::Cpu;
    let bb_dir = dir.join("backbone");
    std::fs::create_dir_all(&bb_dir)?;

    let vocab = 128usize;
    let h = 32usize;
    let embed_dim = 16usize;
    let inter = 64usize;
    let num_layers = shape.num_layers;
    let num_attn_heads = 4usize;
    let ple_dim = 8usize;

    let vis_h = 24usize;
    let vis_inter = 48usize;
    let vis_layers = 2usize;
    let vis_heads = 3usize;
    let vis_kv = 3usize;
    let vis_hd = 8usize;
    let k_pool = 3usize;
    let patch_sz = 4usize;
    let pos_emb_sz = 64usize;
    let pdim = 3 * patch_sz * patch_sz;

    let aud_h = 16usize;
    let aud_layers = 1usize;
    let aud_heads = 2usize;
    let aud_out = 24usize;
    let aud_conv_k = 5usize;
    let sub_c0 = 128usize;
    let sub_c1 = 32usize;
    let sub_in_dim = (sub_c0 / 4) * sub_c1;

    let width = shape.head_width;
    let sab_heads = shape.sab_heads;
    let sab_ffn = shape.sab_ffn;
    let box_d = 24usize;
    let span_proj_d = 16usize;
    let span_max_toks = 16usize;

    std::fs::write(
        dir.join("herb_eg2_config.json"),
        serde_json::json!({
            "model_type": "herb_embeddinggemma2",
            "backbone_name_or_path": "google/embeddinggemma-2-synthetic",
            "text_hidden_size": h,
            "embedding_dim": embed_dim,
            "num_hidden_layers": num_layers,
            "vision_hidden_size": vis_h,
            "pooling_kernel_size": k_pool,
            "head_width": width,
            "sab_heads": sab_heads,
            "sab_ffn": sab_ffn,
            "scalar_mix_stride": shape.scalar_mix_stride,
            "use_scalar_mix": true,
            "per_type_scalar_mix": shape.per_type_scalar_mix,
            "init_scale": 12.0,
            "box_head_dim": box_d,
            "has_box_head": true,
            "has_span_head": include_span_head,
            "span_proj_dim": span_proj_d,
            "span_max_tokens": span_max_toks,
            "cal_a": [0.1, -0.05, 0.2],
            "cal_b": [0.0, 0.05, 0.0]
        })
        .to_string(),
    )?;

    let layer_types: Vec<&str> = (0..num_layers)
        .map(|i| if shape.is_full_attention(i) { "full_attention" } else { "sliding_attention" })
        .collect();
    let per_layer_config: serde_json::Map<String, serde_json::Value> = (0..num_layers)
        .filter(|&i| shape.is_wide_kv_layer(i))
        .map(|i| {
            (
                format!("{i:02}"),
                serde_json::json!({ "head_dim": 16, "num_key_value_heads": 1 }),
            )
        })
        .collect();

    std::fs::write(
        bb_dir.join("config.json"),
        serde_json::json!({
            "model_type": "embeddinggemma2",
            "boi_token_id": 4,
            "image_token_id": 5,
            "eoi_token_id": 6,
            "boa_token_id": 7,
            "audio_token_id": 8,
            "eoa_token_id": 9,
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": h,
                "embedding_dim": embed_dim,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_attn_heads,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "hidden_size_per_layer_input": ple_dim,
                "layer_types": layer_types,
                "per_layer_config": per_layer_config,
                "sliding_window": shape.sliding_window,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" },
                    "full_attention": { "rope_theta": 1000000.0, "rope_type": "default" }
                },
                "bos_token_id": 2,
                "eos_token_id": 1,
                "pad_token_id": 0
            },
            "vision_config": {
                "hidden_size": vis_h,
                "intermediate_size": vis_inter,
                "num_hidden_layers": vis_layers,
                "num_attention_heads": vis_heads,
                "num_key_value_heads": vis_kv,
                "head_dim": vis_hd,
                "pooling_kernel_size": k_pool,
                "default_output_length": 12,
                "patch_size": patch_sz,
                "position_embedding_size": pos_emb_sz,
                "rms_norm_eps": 1e-6,
                "standardize": false,
                "rope_parameters": { "rope_theta": 100.0, "rope_type": "axial" }
            },
            "audio_config": {
                "hidden_size": aud_h,
                "num_hidden_layers": aud_layers,
                "num_attention_heads": aud_heads,
                "output_proj_dims": aud_out,
                "conv_kernel_size": aud_conv_k,
                "attention_chunk_size": 4,
                "attention_context_left": 5,
                "attention_context_right": 0,
                "attention_logit_cap": 50.0,
                "attention_invalid_logits_value": -1.0e9,
                "use_clipped_linears": true,
                "rms_norm_eps": 1e-6,
                "residual_weight": 0.5,
                "gradient_clipping": 1.0e10,
                "subsampling_conv_channels": [sub_c0, sub_c1],
                "hidden_act": "silu"
            }
        })
        .to_string(),
    )?;

    let mut vocab_map = serde_json::Map::new();
    let specials = [
        (0usize, "<pad>"),
        (1, "<eos>"),
        (2, "<bos>"),
        (3, "<unk>"),
        (4, "<|image>"),
        (5, "<|image|>"),
        (6, "<image|>"),
        (7, "<|audio>"),
        (8, "<|audio|>"),
        (9, "<audio|>"),
    ];
    let mut added_tokens = Vec::new();
    for (id, tok) in specials {
        vocab_map.insert(tok.into(), serde_json::Value::from(id));
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    let words = [
        "true", "false", "yes", "no", "angry", "calm", "red", "blue", "low", "high",
        "State", "Question", "Options", "Passed", "Failed", "Healthy", "Broken", "Locate",
        "Check", "Audio",
    ];
    for (i, w) in words.iter().enumerate() {
        vocab_map.insert((*w).into(), serde_json::Value::from(10 + i));
    }
    let word_base = if use_metaspace_sp {
        let sp_words = [
            "▁Alert", "▁😀", "▁token99", "▁here", "▁State", "▁Extract", "▁pii", "▁email",
            "▁name", "▁pii:", "▁email:", "▁name:", "▁tok0", "▁tok1",
        ];
        for (i, w) in sp_words.iter().enumerate() {
            vocab_map.insert((*w).into(), serde_json::Value::from(10 + words.len() + i));
        }
        10 + words.len() + sp_words.len()
    } else {
        10 + words.len()
    };
    for idx in word_base..vocab {
        let tok_idx = idx - word_base;
        let tok_str = if use_metaspace_sp {
            format!("▁tokw{tok_idx}")
        } else {
            format!("tok{tok_idx}")
        };
        vocab_map.insert(tok_str, serde_json::Value::from(idx));
    }
    let pre_tokenizer = if use_metaspace_sp {
        serde_json::json!({
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "always",
            "split": true
        })
    } else {
        serde_json::json!({ "type": "BertPreTokenizer" })
    };
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": pre_tokenizer,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab_map,
                "unk_token": "<unk>"
            }
        })
        .to_string(),
    )?;

    let det = |shape: Vec<usize>, seed: f32| -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|i| (((i as f32 + 1.0) * 0.17 + seed).sin()) * 0.06)
            .collect();
        Ok(Tensor::from_vec(v, shape, &dev)?)
    };

    let mut bb: HashMap<String, Tensor> = HashMap::new();
    // 1. language_model.*
    bb.insert("language_model.embed_tokens.weight".into(), det(vec![vocab, h], 1.0)?);
    bb.insert(
        "language_model.ple.per_layer_model_projection.weight".into(),
        det(vec![num_layers * ple_dim, h], 2.0)?,
    );
    bb.insert(
        "language_model.ple.per_layer_projection_norm.weight".into(),
        Tensor::ones(ple_dim, DType::F32, &dev)?,
    );
    bb.insert("language_model.norm.weight".into(), Tensor::ones(h, DType::F32, &dev)?);
    bb.insert(
        "language_model.embedding_projection.weight".into(),
        det(vec![embed_dim, h], 3.0)?,
    );
    for i in 0..num_layers {
        let p = format!("language_model.layers.{i}");
        let (kv_heads, hd) = if shape.is_wide_kv_layer(i) { (1usize, 16usize) } else { (2usize, 8usize) };
        let q_out = num_attn_heads * hd;
        let kv_out = kv_heads * hd;
        for nm in [
            "input_layernorm.weight",
            "pre_feedforward_layernorm.weight",
        ] {
            bb.insert(format!("{p}.{nm}"), Tensor::ones(h, DType::F32, &dev)?);
        }
        for nm in [
            "post_attention_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "ple_block.post_per_layer_input_norm.weight",
        ] {
            let w = Tensor::from_vec(vec![shape.post_norm_scale; h], h, &dev)?;
            bb.insert(format!("{p}.{nm}"), w);
        }
        bb.insert(format!("{p}.layer_scalar"), Tensor::from_vec(vec![0.9_f32], 1, &dev)?);
        bb.insert(format!("{p}.self_attn.q_norm.weight"), Tensor::ones(hd, DType::F32, &dev)?);
        bb.insert(format!("{p}.self_attn.k_norm.weight"), Tensor::ones(hd, DType::F32, &dev)?);
        bb.insert(format!("{p}.self_attn.q_proj.weight"), det(vec![q_out, h], 10.0 + i as f32)?);
        bb.insert(format!("{p}.self_attn.k_proj.weight"), det(vec![kv_out, h], 11.0 + i as f32)?);
        bb.insert(format!("{p}.self_attn.v_proj.weight"), det(vec![kv_out, h], 12.0 + i as f32)?);
        bb.insert(format!("{p}.self_attn.o_proj.weight"), det(vec![h, q_out], 13.0 + i as f32)?);
        bb.insert(format!("{p}.mlp.gate_proj.weight"), det(vec![inter, h], 14.0 + i as f32)?);
        bb.insert(format!("{p}.mlp.up_proj.weight"), det(vec![inter, h], 15.0 + i as f32)?);
        bb.insert(format!("{p}.mlp.down_proj.weight"), det(vec![h, inter], 16.0 + i as f32)?);
        bb.insert(format!("{p}.ple_block.per_layer_input_gate.weight"), det(vec![ple_dim, h], 17.0 + i as f32)?);
        bb.insert(format!("{p}.ple_block.per_layer_projection.weight"), det(vec![h, ple_dim], 18.0 + i as f32)?);
    }

    // 2. vision_tower.* + embed_vision.*
    bb.insert("vision_tower.patch_embedder.input_proj.weight".into(), det(vec![vis_h, pdim], 20.0)?);
    bb.insert(
        "vision_tower.patch_embedder.position_embedding_table".into(),
        det(vec![2, pos_emb_sz, vis_h], 21.0)?,
    );
    bb.insert("embed_vision.embedding_projection.weight".into(), det(vec![h, vis_h], 22.0)?);
    for i in 0..vis_layers {
        let lp = format!("vision_tower.encoder.layers.{i}");
        for nm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            bb.insert(format!("{lp}.{nm}"), Tensor::ones(vis_h, DType::F32, &dev)?);
        }
        bb.insert(format!("{lp}.self_attn.q_norm.weight"), Tensor::ones(vis_hd, DType::F32, &dev)?);
        bb.insert(format!("{lp}.self_attn.k_norm.weight"), Tensor::ones(vis_hd, DType::F32, &dev)?);
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            bb.insert(format!("{lp}.self_attn.{proj}.linear.weight"), det(vec![vis_h, vis_h], 25.0 + i as f32)?);
        }
        bb.insert(format!("{lp}.mlp.gate_proj.linear.weight"), det(vec![vis_inter, vis_h], 26.0 + i as f32)?);
        bb.insert(format!("{lp}.mlp.up_proj.linear.weight"), det(vec![vis_inter, vis_h], 27.0 + i as f32)?);
        bb.insert(format!("{lp}.mlp.down_proj.linear.weight"), det(vec![vis_h, vis_inter], 28.0 + i as f32)?);
    }

    // 3. audio_tower.* + embed_audio.*
    bb.insert("audio_tower.subsample_conv_projection.layer0.conv.weight".into(), det(vec![sub_c0, 1, 3, 3], 30.0)?);
    bb.insert("audio_tower.subsample_conv_projection.layer0.norm.weight".into(), Tensor::ones(sub_c0, DType::F32, &dev)?);
    bb.insert("audio_tower.subsample_conv_projection.layer1.conv.weight".into(), det(vec![sub_c1, sub_c0, 3, 3], 31.0)?);
    bb.insert("audio_tower.subsample_conv_projection.layer1.norm.weight".into(), Tensor::ones(sub_c1, DType::F32, &dev)?);
    bb.insert(
        "audio_tower.subsample_conv_projection.input_proj_linear.weight".into(),
        det(vec![aud_h, sub_in_dim], 32.0)?,
    );
    let insert_clipped = |map: &mut HashMap<String, Tensor>, prefix: &str, out_d: usize, in_d: usize, seed: f32| -> Result<()> {
        map.insert(format!("{prefix}.linear.weight"), det(vec![out_d, in_d], seed)?);
        map.insert(format!("{prefix}.input_min"), Tensor::from_vec(vec![-10.0_f32], (), &dev)?);
        map.insert(format!("{prefix}.input_max"), Tensor::from_vec(vec![10.0_f32], (), &dev)?);
        map.insert(format!("{prefix}.output_min"), Tensor::from_vec(vec![-10.0_f32], (), &dev)?);
        map.insert(format!("{prefix}.output_max"), Tensor::from_vec(vec![10.0_f32], (), &dev)?);
        Ok(())
    };
    let ap = "audio_tower.layers.0";
    for ff in ["feed_forward1", "feed_forward2"] {
        bb.insert(format!("{ap}.{ff}.pre_layer_norm.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
        bb.insert(format!("{ap}.{ff}.post_layer_norm.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
        insert_clipped(&mut bb, &format!("{ap}.{ff}.ffw_layer_1"), aud_h * 4, aud_h, 33.0)?;
        insert_clipped(&mut bb, &format!("{ap}.{ff}.ffw_layer_2"), aud_h, aud_h * 4, 34.0)?;
    }
    bb.insert(format!("{ap}.norm_pre_attn.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
    bb.insert(format!("{ap}.norm_post_attn.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
    bb.insert(format!("{ap}.norm_out.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
    for p in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.post"] {
        insert_clipped(&mut bb, &format!("{ap}.{p}"), aud_h, aud_h, 35.0)?;
    }
    bb.insert(format!("{ap}.self_attn.relative_k_proj.weight"), det(vec![aud_h, aud_h], 36.0)?);
    bb.insert(format!("{ap}.self_attn.per_dim_scale"), Tensor::zeros(aud_h / aud_heads, DType::F32, &dev)?);
    bb.insert(format!("{ap}.lconv1d.pre_layer_norm.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
    insert_clipped(&mut bb, &format!("{ap}.lconv1d.linear_start"), aud_h * 2, aud_h, 37.0)?;
    insert_clipped(&mut bb, &format!("{ap}.lconv1d.linear_end"), aud_h, aud_h, 38.0)?;
    bb.insert(format!("{ap}.lconv1d.depthwise_conv1d.weight"), det(vec![aud_h, 1, aud_conv_k], 39.0)?);
    bb.insert(format!("{ap}.lconv1d.conv_norm.weight"), Tensor::ones(aud_h, DType::F32, &dev)?);
    bb.insert("audio_tower.output_proj.weight".into(), det(vec![aud_out, aud_h], 40.0)?);
    bb.insert("audio_tower.output_proj.bias".into(), Tensor::zeros(aud_out, DType::F32, &dev)?);
    bb.insert("embed_audio.embedding_projection.weight".into(), det(vec![h, aud_out], 41.0)?);

    candle_core::safetensors::save(&bb, bb_dir.join("model.safetensors"))?;

    // 4. herb_eg2_heads.safetensors: head.* + box_head.*
    let n_sel = shape.selected_count();
    let mut hd: HashMap<String, Tensor> = HashMap::new();
    if shape.per_type_scalar_mix {
        let mut logits = Vec::with_capacity(3 * n_sel);
        for qt in 0..3 {
            for k in 0..n_sel {
                logits.push(((qt as f32 - 1.0) * 0.8) + ((k as f32) - (n_sel as f32) * 0.5) * 0.45);
            }
        }
        hd.insert("head.scalar_mix.layer_logits".into(), Tensor::from_vec(logits, (3, n_sel), &dev)?);
        hd.insert("head.scalar_mix.gamma".into(), Tensor::from_vec(vec![0.8_f32, 1.3, 1.1], 3, &dev)?);
    } else {
        hd.insert("head.scalar_mix.layer_logits".into(), Tensor::zeros(n_sel, DType::F32, &dev)?);
        hd.insert("head.scalar_mix.gamma".into(), Tensor::ones(1, DType::F32, &dev)?);
    }
    for i in 0..n_sel {
        hd.insert(format!("head.scalar_mix.norms.{i}.weight"), Tensor::ones(h, DType::F32, &dev)?);
    }
    hd.insert("head.span_pool.q_query".into(), det(vec![h], 50.0)?);
    hd.insert("head.span_pool.o_query".into(), det(vec![h], 51.0)?);
    hd.insert("head.q_proj.weight".into(), det(vec![width, h], 52.0)?);
    hd.insert("head.o_proj.weight".into(), det(vec![width, h], 53.0)?);
    hd.insert("head.rank_mlp.0.weight".into(), det(vec![width / 2, 2], 54.0)?);
    hd.insert("head.rank_mlp.0.bias".into(), Tensor::zeros(width / 2, DType::F32, &dev)?);
    hd.insert("head.rank_mlp.2.weight".into(), det(vec![width, width / 2], 55.0)?);
    hd.insert("head.rank_mlp.2.bias".into(), Tensor::zeros(width, DType::F32, &dev)?);
    hd.insert("head.rank_gate".into(), Tensor::from_vec(vec![0.25_f32], (), &dev)?);
    hd.insert("head.sab.norm1.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
    hd.insert("head.sab.norm2.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
    hd.insert("head.sab.qkv.weight".into(), det(vec![3 * width, width], 56.0)?);
    hd.insert("head.sab.out_proj.weight".into(), det(vec![width, width], 57.0)?);
    hd.insert("head.sab.ffn_in.weight".into(), det(vec![sab_ffn, width], 58.0)?);
    hd.insert("head.sab.ffn_out.weight".into(), det(vec![width, sab_ffn], 59.0)?);
    hd.insert("head.lin_norm.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
    hd.insert("head.lin_readout.weight".into(), det(vec![1, width], 60.0)?);
    hd.insert("head.log_scale".into(), Tensor::from_vec(vec![2.4_f32, 2.4, 2.4], 3, &dev)?);
    hd.insert("head.card_slope".into(), Tensor::zeros(3, DType::F32, &dev)?);
    hd.insert("head.lin_gate".into(), Tensor::from_vec(vec![0.25_f32, 0.25, 0.25], 3, &dev)?);

    let add_ln = |t: &mut HashMap<String, Tensor>, p: &str, d: usize| -> Result<()> {
        t.insert(format!("{p}.weight"), Tensor::ones(d, DType::F32, &dev)?);
        t.insert(format!("{p}.bias"), Tensor::zeros(d, DType::F32, &dev)?);
        Ok(())
    };
    let add_lin = |t: &mut HashMap<String, Tensor>, p: &str, out_d: usize, in_d: usize, bias: bool, sd: f32| -> Result<()> {
        t.insert(format!("{p}.weight"), det(vec![out_d, in_d], sd)?);
        if bias {
            t.insert(format!("{p}.bias"), Tensor::zeros(out_d, DType::F32, &dev)?);
        }
        Ok(())
    };
    let add_sep = |t: &mut HashMap<String, Tensor>, p: &str, d: usize, sd: f32| -> Result<()> {
        t.insert(format!("{p}.dw.weight"), det(vec![d, 1, 3, 3], sd)?);
        t.insert(format!("{p}.dw.bias"), Tensor::zeros(d, DType::F32, &dev)?);
        add_ln(t, &format!("{p}.gn"), d)?;
        t.insert(format!("{p}.pw1.weight"), det(vec![d * 2, d, 1, 1], sd + 0.1)?);
        t.insert(format!("{p}.pw1.bias"), Tensor::zeros(d * 2, DType::F32, &dev)?);
        t.insert(format!("{p}.pw2.weight"), det(vec![d, d * 2, 1, 1], sd + 0.2)?);
        t.insert(format!("{p}.pw2.bias"), Tensor::zeros(d, DType::F32, &dev)?);
        Ok(())
    };

    add_ln(&mut hd, "box_head.ctx_proj.0", h)?;
    add_lin(&mut hd, "box_head.ctx_proj.1", box_d, h, true, 70.0)?;
    add_lin(&mut hd, "box_head.coarse_coord_proj.0", box_d, 4, true, 71.0)?;
    add_lin(&mut hd, "box_head.coarse_coord_proj.2", box_d, box_d, true, 72.0)?;
    add_sep(&mut hd, "box_head.coarse_conv", box_d, 73.0)?;
    add_ln(&mut hd, "box_head.vis_proj.0", vis_h)?;
    add_lin(&mut hd, "box_head.vis_proj.1", box_d, vis_h, true, 74.0)?;
    add_lin(&mut hd, "box_head.vis_raw_proj", box_d, vis_h, false, 75.0)?;
    add_lin(&mut hd, "box_head.mag_proj", box_d, 1, true, 76.0)?;
    add_lin(&mut hd, "box_head.hi_coord_proj.0", box_d, 4, true, 77.0)?;
    add_lin(&mut hd, "box_head.hi_coord_proj.2", box_d, box_d, true, 78.0)?;
    hd.insert("box_head.fpn_fuse.0.weight".into(), det(vec![box_d, box_d * 2, 1, 1], 79.0)?);
    hd.insert("box_head.fpn_fuse.0.bias".into(), Tensor::zeros(box_d, DType::F32, &dev)?);
    add_ln(&mut hd, "box_head.fpn_fuse.1", box_d)?;
    add_sep(&mut hd, "box_head.fpn_conv1", box_d, 80.0)?;
    add_sep(&mut hd, "box_head.fpn_conv2", box_d, 81.0)?;
    let mask_mid = (box_d / 2).max(16);
    hd.insert("box_head.mask_head.0.weight".into(), det(vec![mask_mid, box_d, 3, 3], 82.0)?);
    hd.insert("box_head.mask_head.0.bias".into(), Tensor::zeros(mask_mid, DType::F32, &dev)?);
    add_ln(&mut hd, "box_head.mask_head.1", mask_mid)?;
    hd.insert("box_head.mask_head.3.weight".into(), det(vec![1, mask_mid, 1, 1], 83.0)?);
    hd.insert("box_head.mask_head.3.bias".into(), Tensor::zeros(1, DType::F32, &dev)?);
    let edge_in = box_d * 3 + 2;
    add_ln(&mut hd, "box_head.y_head.0", edge_in)?;
    add_lin(&mut hd, "box_head.y_head.1", box_d, edge_in, true, 84.0)?;
    add_lin(&mut hd, "box_head.y_head.3", 4, box_d, true, 85.0)?;
    add_ln(&mut hd, "box_head.x_head.0", edge_in)?;
    add_lin(&mut hd, "box_head.x_head.1", box_d, edge_in, true, 86.0)?;
    add_lin(&mut hd, "box_head.x_head.3", 4, box_d, true, 87.0)?;
    add_ln(&mut hd, "box_head.summary_proj.0", h)?;
    add_lin(&mut hd, "box_head.summary_proj.1", box_d, h, true, 88.0)?;
    add_ln(&mut hd, "box_head.conf_head.0", box_d * 2 + 10)?;
    add_lin(&mut hd, "box_head.conf_head.1", box_d, box_d * 2 + 10, true, 89.0)?;
    add_lin(&mut hd, "box_head.conf_head.3", 1, box_d, true, 90.0)?;

    if include_span_head {
        add_lin(&mut hd, "span_head.start_proj", span_proj_d, h, true, 91.0)?;
        add_lin(&mut hd, "span_head.end_proj", span_proj_d, h, true, 92.0)?;
        add_lin(&mut hd, "span_head.start_out", 1, span_proj_d, true, 93.0)?;
        add_lin(&mut hd, "span_head.end_out", 1, span_proj_d, true, 94.0)?;
        hd.insert("span_head.biaffine".into(), Tensor::eye(span_proj_d, DType::F32, &dev)?);
        let mut width_vals = vec![-5.0_f32; span_max_toks];
        width_vals[0] = 5.0;
        hd.insert(
            "span_head.width_emb.weight".into(),
            Tensor::from_vec(width_vals, (span_max_toks, 1), &dev)?,
        );
        hd.insert(
            "span_head.span_proj.weight".into(),
            Tensor::eye(span_proj_d, DType::F32, &dev)?,
        );
        add_lin(&mut hd, "span_head.label_proj", span_proj_d, h, false, 95.0)?;
        add_lin(&mut hd, "span_head.present", 1, h + 1, true, 96.0)?;
        hd.insert("span_head.present.bias".into(), Tensor::from_vec(vec![3.0_f32], 1, &dev)?);
        hd.insert("span_head.cal_span_T".into(), Tensor::new(1.0_f32, &dev)?);
    }

    candle_core::safetensors::save(&hd, dir.join("herb_eg2_heads.safetensors"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::tempdir;

    fn write_synthetic_eg2_bundle(dir: &Path) -> Result<()> {
        let h = 32usize;
        let emb_dim = 48usize;
        let inter = 64usize;
        let n_layers = 6usize;
        let ple_dim = 24usize;
        let width = 24usize;
        let sab_heads = 4usize;
        let sab_ffn = 48usize;
        let vocab = 128usize;

        let bb_dir = dir.join("backbone");
        std::fs::create_dir_all(&bb_dir)?;

        let eg2_cfg = serde_json::json!({
            "model_type": "herb_embeddinggemma2",
            "backbone_name_or_path": "synthetic/eg2",
            "text_hidden_size": h,
            "embedding_dim": emb_dim,
            "num_hidden_layers": n_layers,
            "vision_hidden_size": 32,
            "pooling_kernel_size": 3,
            "head_width": width,
            "sab_heads": sab_heads,
            "sab_ffn": sab_ffn,
            "scalar_mix_stride": 2,
            "use_scalar_mix": true,
            "per_type_scalar_mix": false,
            "init_scale": 12.0,
            "box_head_dim": 24,
            "has_box_head": false,
            "cal_a": [0.1, -0.05, 0.2],
            "cal_b": [0.0, 0.05, 0.0]
        });
        std::fs::write(
            dir.join("herb_eg2_config.json"),
            serde_json::to_string_pretty(&eg2_cfg)?,
        )?;

        let bb_cfg = serde_json::json!({
            "model_type": "embedding_gemma2",
            "boi_token_id": 255999,
            "boa_token_id": 256000,
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "eoi_token_id": 258882,
            "eoa_token_id": 258883,
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": h,
                "embedding_dim": emb_dim,
                "intermediate_size": inter,
                "num_hidden_layers": n_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "hidden_size_per_layer_input": ple_dim,
                "sliding_window": 4,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "bos_token_id": 2,
                "eos_token_id": 1,
                "pad_token_id": 0,
                "layer_types": [
                    "sliding_attention", "sliding_attention", "sliding_attention",
                    "sliding_attention", "sliding_attention", "full_attention"
                ],
                "per_layer_config": {
                    "05": {"head_dim": 32, "num_key_value_heads": 1}
                },
                "rope_parameters": {
                    "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
                }
            },
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "pooling_kernel_size": 3
            },
            "audio_config": {
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "output_proj_dims": 32,
                "conv_kernel_size": 5,
                "attention_chunk_size": 12,
                "attention_context_left": 13
            }
        });
        std::fs::write(
            bb_dir.join("config.json"),
            serde_json::to_string_pretty(&bb_cfg)?,
        )?;

        // WordLevel tokenizer covering prompt structure & test tokens cleanly.
        let words = [
            "<pad>", "<eos>", "<bos>", "<unk>", "Question:", "Options:", "-", "paid:", "tier:",
            "false:", "true:", "yes", "no", "alpha", "beta", "gamma", "low", "medium", "high",
            "A:", "B:", "C:", "low:", "medium:", "high:", "Check", "status", "Pick", "option",
            "Rate", "quality", "true", "false", "Status", "ok", "fail",
        ];
        let mut vocab_map = serde_json::Map::new();
        for (i, w) in words.iter().enumerate() {
            vocab_map.insert((*w).into(), Value::from(i));
        }
        for i in words.len()..vocab {
            vocab_map.insert(format!("w{i}"), Value::from(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>"}
        });
        std::fs::write(bb_dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;

        // Deterministic F32 backbone weights
        let dev = Device::Cpu;
        let det = |shape: Vec<usize>, seed: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + 1.0) * 0.13 + seed).sin()) * 0.08)
                .collect();
            Ok(Tensor::from_vec(v, shape, &dev)?)
        };
        let mut bb: HashMap<String, Tensor> = HashMap::new();
        bb.insert("language_model.embed_tokens.weight".into(), det(vec![vocab, h], 0.1)?);
        bb.insert(
            "language_model.ple.per_layer_model_projection.weight".into(),
            det(vec![n_layers * ple_dim, h], 0.2)?,
        );
        bb.insert(
            "language_model.ple.per_layer_projection_norm.weight".into(),
            Tensor::ones(ple_dim, DType::F32, &dev)?,
        );
        bb.insert("language_model.norm.weight".into(), Tensor::ones(h, DType::F32, &dev)?);
        bb.insert(
            "language_model.embedding_projection.weight".into(),
            det(vec![emb_dim, h], 0.3)?,
        );
        for i in 0..n_layers {
            let p = format!("language_model.layers.{i}");
            let (hd, kv) = if i == 5 { (32usize, 1usize) } else { (16usize, 2usize) };
            let q_out = 4 * hd;
            let kv_out = kv * hd;
            for nm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "ple_block.post_per_layer_input_norm.weight",
            ] {
                bb.insert(format!("{p}.{nm}"), Tensor::ones(h, DType::F32, &dev)?);
            }
            bb.insert(format!("{p}.layer_scalar"), Tensor::from_vec(vec![0.95f32], 1, &dev)?);
            bb.insert(format!("{p}.self_attn.q_norm.weight"), Tensor::ones(hd, DType::F32, &dev)?);
            bb.insert(format!("{p}.self_attn.k_norm.weight"), Tensor::ones(hd, DType::F32, &dev)?);
            bb.insert(format!("{p}.self_attn.q_proj.weight"), det(vec![q_out, h], i as f32 + 1.0)?);
            bb.insert(format!("{p}.self_attn.k_proj.weight"), det(vec![kv_out, h], i as f32 + 2.0)?);
            bb.insert(format!("{p}.self_attn.v_proj.weight"), det(vec![kv_out, h], i as f32 + 3.0)?);
            bb.insert(format!("{p}.self_attn.o_proj.weight"), det(vec![h, q_out], i as f32 + 4.0)?);
            bb.insert(format!("{p}.mlp.gate_proj.weight"), det(vec![inter, h], i as f32 + 5.0)?);
            bb.insert(format!("{p}.mlp.up_proj.weight"), det(vec![inter, h], i as f32 + 6.0)?);
            bb.insert(format!("{p}.mlp.down_proj.weight"), det(vec![h, inter], i as f32 + 7.0)?);
            bb.insert(
                format!("{p}.ple_block.per_layer_input_gate.weight"),
                det(vec![ple_dim, h], i as f32 + 8.0)?,
            );
            bb.insert(
                format!("{p}.ple_block.per_layer_projection.weight"),
                det(vec![h, ple_dim], i as f32 + 9.0)?,
            );
        }
        candle_core::safetensors::save(&bb, bb_dir.join("model.safetensors"))?;

        // Deterministic F32 decision head matching herb_eg2_heads.safetensors (`head.*` prefix)
        let n_sel = 3usize; // stride 2 on 6 layers -> [1, 3, 5]
        let mut hd_map: HashMap<String, Tensor> = HashMap::new();
        hd_map.insert(
            "head.scalar_mix.layer_logits".into(),
            Tensor::from_vec(vec![-0.5f32, 0.0, 0.5], n_sel, &dev)?,
        );
        hd_map.insert("head.scalar_mix.gamma".into(), Tensor::from_vec(vec![1.1f32], 1, &dev)?);
        for i in 0..n_sel {
            hd_map.insert(
                format!("head.scalar_mix.norms.{i}.weight"),
                Tensor::ones(h, DType::F32, &dev)?,
            );
        }
        hd_map.insert("head.span_pool.q_query".into(), det(vec![h], 10.1)?);
        hd_map.insert("head.span_pool.o_query".into(), det(vec![h], 10.2)?);
        hd_map.insert("head.q_proj.weight".into(), det(vec![width, h], 11.1)?);
        hd_map.insert("head.o_proj.weight".into(), det(vec![width, h], 11.2)?);
        hd_map.insert("head.rank_mlp.0.weight".into(), det(vec![width / 2, 2], 12.1)?);
        hd_map.insert("head.rank_mlp.0.bias".into(), Tensor::zeros(width / 2, DType::F32, &dev)?);
        hd_map.insert("head.rank_mlp.2.weight".into(), det(vec![width, width / 2], 12.2)?);
        hd_map.insert("head.rank_mlp.2.bias".into(), Tensor::zeros(width, DType::F32, &dev)?);
        hd_map.insert("head.rank_gate".into(), Tensor::new(0.25f32, &dev)?);
        hd_map.insert("head.sab.norm1.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
        hd_map.insert("head.sab.qkv.weight".into(), det(vec![3 * width, width], 13.1)?);
        hd_map.insert("head.sab.out_proj.weight".into(), det(vec![width, width], 13.2)?);
        hd_map.insert("head.sab.norm2.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
        hd_map.insert("head.sab.ffn_in.weight".into(), det(vec![sab_ffn, width], 13.3)?);
        hd_map.insert("head.sab.ffn_out.weight".into(), det(vec![width, sab_ffn], 13.4)?);
        hd_map.insert("head.lin_norm.weight".into(), Tensor::ones(width, DType::F32, &dev)?);
        hd_map.insert("head.lin_readout.weight".into(), det(vec![1, width], 14.1)?);
        hd_map.insert(
            "head.log_scale".into(),
            Tensor::from_vec(vec![2.4f32, 2.4, 2.4], 3, &dev)?,
        );
        hd_map.insert("head.card_slope".into(), Tensor::zeros(3, DType::F32, &dev)?);
        hd_map.insert("head.lin_gate".into(), Tensor::from_vec(vec![0.25f32, 0.25, 0.25], 3, &dev)?);
        candle_core::safetensors::save(&hd_map, dir.join("herb_eg2_heads.safetensors"))?;
        Ok(())
    }

    #[test]
    fn e2e_decision_pipeline_noul_choice_score_and_bf16_f32_head_proj() -> Result<()> {
        let tmp = tempdir()?;
        write_synthetic_eg2_bundle(tmp.path())?;

        let pipe_f32 = Eg2DecisionPipeline::load(
            &tmp.path().to_string_lossy(),
            None,
            DType::F32,
            &Device::Cpu,
        )?;
        assert_eq!(pipe_f32.selected_indices, vec![1, 3, 5]);
        assert_eq!(pipe_f32.text_model.norm.weight.dtype(), DType::F32);
        assert_eq!(pipe_f32.text_model.embedding_projection.weight().dtype(), DType::F32);

        // Lock in BF16 trunk + F32 norm & embedding_projection contract
        let pipe_bf16 = Eg2DecisionPipeline::load(
            &tmp.path().to_string_lossy(),
            None,
            DType::BF16,
            &Device::Cpu,
        )?;
        assert_eq!(pipe_bf16.text_model.dtype, DType::BF16);
        assert_eq!(pipe_bf16.text_model.norm.weight.dtype(), DType::F32);
        assert_eq!(pipe_bf16.text_model.embedding_projection.weight().dtype(), DType::F32);

        // 1. Noul passed with inverted caller map order {"true": ..., "false": ...} must still emit
        // canonical ["false", "true"] AND resolve R1 p_true strictly from key "true" (index 1, NOT probs[0]!)
        let mut noul_opts_rev = IndexMap::new();
        noul_opts_rev.insert("true".into(), Value::String("yes".into()));
        noul_opts_rev.insert("false".into(), Value::String("no".into()));
        let mut noul_opts_canon = IndexMap::new();
        noul_opts_canon.insert("false".into(), Value::String("no".into()));
        noul_opts_canon.insert("true".into(), Value::String("yes".into()));

        // 2. Choice passed unsorted {"C": ..., "A": ..., "B": ...} -> sorted ["A", "B", "C"]
        let mut choice_opts = IndexMap::new();
        choice_opts.insert("C".into(), Value::String("gamma".into()));
        choice_opts.insert("A".into(), Value::String("alpha".into()));
        choice_opts.insert("B".into(), Value::String("beta".into()));

        // 3. Score passed non-alphabetically ["low", "medium", "high"] -> MUST preserve insertion order!
        let mut score_opts = IndexMap::new();
        score_opts.insert("low".into(), Value::String("low".into()));
        score_opts.insert("medium".into(), Value::String("medium".into()));
        score_opts.insert("high".into(), Value::String("high".into()));

        let state_txt = Value::String("Status ok".into());
        let batch = vec![
            Eg2DecisionInput {
                state: Some(&state_txt),
                question: "Check status",
                options: &noul_opts_rev,
                kind: "noul",
            },
            Eg2DecisionInput {
                state: Some(&state_txt),
                question: "Pick option",
                options: &choice_opts,
                kind: "choice",
            },
            Eg2DecisionInput {
                state: Some(&state_txt),
                question: "Rate quality",
                options: &score_opts,
                kind: "score",
            },
        ];

        let res = pipe_f32.predict_decisions(&batch, true)?;
        assert_eq!(res.len(), 3);

        // Check noul R1 polarity
        assert_eq!(res[0].opt_keys, vec!["false", "true"]);
        assert_eq!(res[0].q_type_id, QTYPE_NOUL);
        let p_true = res[0].p_true.expect("noul must set p_true");
        assert!((p_true - res[0].probs[1]).abs() < 1e-12);
        assert!((res[0].probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        // Verify caller dict insertion order on noul gives identical probs & p_true
        let res_canon = pipe_f32.predict_decisions(
            &[Eg2DecisionInput {
                state: Some(&state_txt),
                question: "Check status",
                options: &noul_opts_canon,
                kind: "noul",
            }],
            true,
        )?;
        assert!((res_canon[0].p_true.unwrap() - p_true).abs() < 1e-5);

        // Check choice alphabetical keys & calibrated probabilities
        assert_eq!(res[1].opt_keys, vec!["A", "B", "C"]);
        assert_eq!(res[1].q_type_id, QTYPE_CHOICE);
        assert!(res[1].p_true.is_none());
        assert!((res[1].probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        // Check score preserves ordinal insertion order ("low", "medium", "high" - NOT "high", "low", "medium")
        assert_eq!(res[2].opt_keys, vec!["low", "medium", "high"]);
        assert_eq!(res[2].q_type_id, QTYPE_SCORE);
        assert!(res[2].p_true.is_none());
        assert!((res[2].probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        // Check BF16 inference stays close to F32 on decisions + normalized 768-d embedding
        let res_bf16 = pipe_bf16.predict_decisions(&batch, true)?;
        for i in 0..3 {
            let l2: f32 = res_bf16[i].pooled_embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((l2 - 1.0).abs() < 1e-4, "item {i} L2={l2}");
            for (pf, pb) in res[i].probs.iter().zip(res_bf16[i].probs.iter()) {
                assert!(
                    (pf - pb).abs() < 0.05,
                    "synthetic bf16 vs f32 item {i} diff={}",
                    (pf - pb).abs()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_eg2_span_head_optional_loading_and_r6_tap_contract() -> Result<()> {
        let tmp_off = tempdir()?;
        write_synthetic_eg2_full_bundle_with_opts(tmp_off.path(), false, false)?;
        let bundle_off = crate::config::ModelFiles::resolve(&tmp_off.path().to_string_lossy())?
            .eg2_bundle
            .expect("eg2 bundle");
        let rt_off = Eg2OmniRuntime::load_from_bundle(
            &bundle_off,
            &tmp_off.path().join("tokenizer.json"),
            DType::F32,
            &Device::Cpu,
        )?;
        assert!(rt_off.span_head.is_none());

        // Even if herb_eg2_config.json flips has_span_head=true, omitting span_head.* tensors keeps span_head None.
        let cfg_path = tmp_off.path().join("herb_eg2_config.json");
        let mut cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        cfg_json["has_span_head"] = serde_json::Value::Bool(true);
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_json)?)?;
        let rt_stale = Eg2OmniRuntime::load_from_bundle(
            &bundle_off,
            &tmp_off.path().join("tokenizer.json"),
            DType::F32,
            &Device::Cpu,
        )?;
        assert!(rt_stale.span_head.is_none());

        // With span_head.* tensors present: loads SpanBilinearHead and forward_span_hidden returns
        // R6 pre-projection language_model.layers[-1] [1, L, h] (NOT post-projection embed_dim).
        let tmp_on = tempdir()?;
        write_synthetic_eg2_full_bundle_with_opts(tmp_on.path(), true, true)?;
        let bundle_on = crate::config::ModelFiles::resolve(&tmp_on.path().to_string_lossy())?
            .eg2_bundle
            .expect("eg2 bundle");
        let rt_on = Eg2OmniRuntime::load_from_bundle(
            &bundle_on,
            &tmp_on.path().join("tokenizer.json"),
            DType::BF16,
            &Device::Cpu,
        )?;
        let head = rt_on.span_head.as_ref().expect("expected loaded span_head");
        assert_eq!(head.proj_dim, rt_on.eg2_config.span_proj_dim);
        assert_eq!(head.dtype, DType::F32);

        let ids = [2u32, 30, 31, 32, 33, 1];
        let h_r6 = rt_on.forward_span_hidden(&ids)?;
        let (b, l, d) = h_r6.dims3()?;
        assert_eq!((b, l, d), (1, ids.len(), rt_on.eg2_config.text_hidden_size));
        assert_ne!(d, rt_on.eg2_config.embedding_dim);

        let last_idx = rt_on.num_layers() - 1;
        let ids_t = Tensor::from_slice(&ids, (1, ids.len()), &Device::Cpu)?;
        let ref_out = rt_on
            .text_model
            .forward_with_taps(&ids_t, None, Some(&[last_idx]))?;
        let diff = (h_r6.to_dtype(DType::F32)?
            - ref_out.last_layer_hidden_states.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-6, "R6 span hidden tap drifted: {diff}");
        Ok(())
    }

    #[test]
    fn lever_a_eg2_wide_head_per_type_stride6_and_full_upper_layers_parity() -> Result<()> {
        use crate::render::{SequencePass, QTYPE_CHOICE, QTYPE_NOUL, QTYPE_SCORE};

        let tmp = tempdir()?;
        let dir = tmp.path();
        let dev = Device::Cpu;
        write_synthetic_eg2_full_bundle_custom(
            dir,
            false,
            false,
            SyntheticEg2TextShape {
                num_layers: 24,
                head_width: 768,
                sab_heads: 8,
                sab_ffn: 1536,
                scalar_mix_stride: 6,
                per_type_scalar_mix: true,
                sliding_window: 2048,
                full_from_layer: Some(12),
                post_norm_scale: 0.15,
            },
        )?;

        let bundle = crate::config::ModelFiles::resolve(&dir.to_string_lossy())?
            .eg2_bundle
            .expect("eg2 bundle");
        let rt_f32 = Eg2OmniRuntime::load_from_bundle(&bundle, &dir.join("tokenizer.json"), DType::F32, &dev)?;
        let rt_bf16 = Eg2OmniRuntime::load_from_bundle(&bundle, &dir.join("tokenizer.json"), DType::BF16, &dev)?;

        // Verify all 4 Lever A config dimensions loaded faithfully
        assert_eq!(rt_f32.eg2_config.head_width, 768);
        assert_eq!(rt_f32.eg2_config.sab_heads, 8);
        assert_eq!(rt_f32.eg2_config.sab_ffn, 1536);
        assert!(rt_f32.eg2_config.per_type_scalar_mix);
        assert_eq!(rt_f32.eg2_config.scalar_mix_stride, 6);
        assert_eq!(rt_f32.selected_indices, vec![5, 11, 17, 23]);
        assert_eq!(rt_f32.head.selected_indices, vec![5, 11, 17, 23]);
        assert_eq!(rt_f32.text_model.layers[0].self_attn.sliding_window, Some(2048));
        assert!((rt_f32.text_model.layers[0].self_attn.rope_theta - 10_000.0).abs() < 1e-6);
        for idx in 12..24 {
            assert_eq!(rt_f32.text_model.layers[idx].self_attn.sliding_window, None, "layer {idx} should be full_attention");
            assert!((rt_f32.text_model.layers[idx].self_attn.rope_theta - 1_000_000.0).abs() < 1e-6);
        }

        // Verify mixed-q_type score_batch parity: batched [choice, score, noul] vs individual passes + F32 vs BF16
        let mk_pass = |ids: Vec<u32>, q_span: (usize, usize), o_spans: Vec<(usize, usize)>, q_type_id: usize| {
            let unpadded_len = ids.len();
            SequencePass {
                input_ids: ids,
                q_span,
                o_spans,
                q_type_id,
                unpadded_len,
                truncated: false,
                dropped_state_tokens: 0,
                media: None,
                raw_q_ids: None,
                raw_o_ids: None,
                adapter: None,
            }
        };
        let p_choice = mk_pass(vec![2, 28, 10, 17, 20, 18, 21, 1], (1, 2), vec![(3, 5), (5, 7)], QTYPE_CHOICE);
        let p_score = mk_pass(vec![2, 29, 10, 23, 25, 24, 26, 1], (1, 2), vec![(3, 5), (5, 7)], QTYPE_SCORE);
        let p_noul = mk_pass(vec![2, 27, 10, 14, 16, 13, 15, 1], (1, 2), vec![(3, 5), (5, 7)], QTYPE_NOUL);

        let mixed_f32 = rt_f32.score_batch(&[p_choice.clone(), p_score.clone(), p_noul.clone()], true)?;
        let ind_choice = rt_f32.score_batch(&[p_choice.clone()], true)?;
        let ind_score = rt_f32.score_batch(&[p_score.clone()], true)?;
        let ind_noul = rt_f32.score_batch(&[p_noul.clone()], true)?;
        for (batched, single) in [
            (&mixed_f32[0], &ind_choice[0]),
            (&mixed_f32[1], &ind_score[0]),
            (&mixed_f32[2], &ind_noul[0]),
        ] {
            assert_eq!(batched.len(), single.len());
            for (a, b) in batched.iter().zip(single.iter()) {
                // Allow minor f32 SIMD accumulation variance across 24 layers + 768-wide SAB * exp(2.4).
                assert!(a.is_finite() && (a - b).abs() < 5e-4, "batched={a} vs single={b}");
            }
            for (pa, pb) in crate::render::softmax_f32(batched)
                .iter()
                .zip(crate::render::softmax_f32(single).iter())
            {
                assert!((pa - pb).abs() < 1e-4, "prob batched={pa} vs single={pb}");
            }
        }

        let mixed_bf16 = rt_bf16.score_batch(&[p_choice, p_score, p_noul], true)?;
        for (lf, lb) in mixed_f32.iter().zip(mixed_bf16.iter()) {
            let pf = crate::render::softmax_f32(lf);
            let pb = crate::render::softmax_f32(lb);
            for (a, b) in pf.iter().zip(pb.iter()) {
                assert!(b.is_finite() && (a - b).abs() < 0.05, "F32={a} vs BF16={b}");
            }
        }
        Ok(())
    }

    #[test]
    fn modality_aware_calibrator_honors_explicit_unscaled_override() -> Result<()> {
        let tmp = tempdir()?;
        let dir = tmp.path();
        write_synthetic_eg2_full_bundle_custom(
            dir,
            false,
            false,
            SyntheticEg2TextShape {
                num_layers: 2,
                head_width: 32,
                sab_heads: 2,
                sab_ffn: 64,
                scalar_mix_stride: 1,
                per_type_scalar_mix: false,
                sliding_window: 512,
                full_from_layer: None,
                post_norm_scale: 0.15,
            },
        )?;
        let cfg_path = dir.join("herb_eg2_config.json");
        let mut cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        cfg_val["cal_a"] = serde_json::json!([0.5, 0.4, 1.3]);
        cfg_val["cal_b"] = serde_json::json!([-0.02, 0.0, 0.0]);
        cfg_val["audio_cal_a"] = serde_json::json!([0.0, 0.0, 0.0]);
        cfg_val["audio_cal_b"] = serde_json::json!([0.0, 0.0, 0.0]);
        cfg_val["omni_cal_a"] = serde_json::json!([0.25, 0.0, 0.1]);
        cfg_val["omni_cal_b"] = serde_json::json!([0.0, 0.0, 0.0]);
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val)?)?;

        let bundle = crate::config::ModelFiles::resolve(&dir.to_string_lossy())?
            .eg2_bundle
            .expect("eg2 bundle");
        let rt = Eg2OmniRuntime::load_from_bundle(&bundle, &dir.join("tokenizer.json"), DType::F32, &Device::Cpu)?;

        // Text uses cal_a/b
        assert_eq!(rt.resolve_modality_calibrator(false, false), ([0.5, 0.4, 1.3], [-0.02, 0.0, 0.0]));
        // Vision omitted -> falls back to cal_a/b
        assert_eq!(rt.resolve_modality_calibrator(true, false), ([0.5, 0.4, 1.3], [-0.02, 0.0, 0.0]));
        // Audio explicitly [0,0,0] -> stays strictly unscaled ([0,0,0]) rather than falling back to cal_a
        assert_eq!(rt.resolve_modality_calibrator(false, true), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
        // Omni explicitly [0.25, 0.0, 0.1]
        assert_eq!(rt.resolve_modality_calibrator(true, true), ([0.25, 0.0, 0.1], [0.0, 0.0, 0.0]));
        Ok(())
    }

    #[test]
    fn test_shared_state_packed_multi_question_isolation_and_modality_calibrators() -> Result<()> {
        let tmp = tempdir()?;
        let dir = tmp.path();
        write_synthetic_eg2_full_bundle_custom(
            dir,
            false,
            false,
            SyntheticEg2TextShape {
                num_layers: 2,
                head_width: 32,
                sab_heads: 2,
                sab_ffn: 64,
                scalar_mix_stride: 1,
                per_type_scalar_mix: false,
                sliding_window: 512,
                full_from_layer: None,
                post_norm_scale: 0.15,
            },
        )?;
        let cfg_path = dir.join("herb_eg2_config.json");
        let mut cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        cfg_val["cal_a"] = serde_json::json!([0.3, -0.2, 0.4]);
        cfg_val["cal_b"] = serde_json::json!([0.05, 0.0, 0.0]);
        cfg_val["vision_cal_a"] = serde_json::json!([0.7, 0.1, -0.3]);
        cfg_val["vision_cal_b"] = serde_json::json!([0.1, 0.05, 0.0]);
        cfg_val["audio_cal_a"] = serde_json::json!([-0.4, 0.25, 0.6]);
        cfg_val["audio_cal_b"] = serde_json::json!([0.0, -0.05, 0.0]);
        cfg_val["omni_cal_a"] = serde_json::json!([0.9, 0.5, 0.8]);
        cfg_val["omni_cal_b"] = serde_json::json!([0.15, 0.0, 0.0]);
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val)?)?;

        let bundle = crate::config::ModelFiles::resolve(&dir.to_string_lossy())?
            .eg2_bundle
            .expect("eg2 bundle");
        let rt = Eg2OmniRuntime::load_from_bundle(&bundle, &dir.join("tokenizer.json"), DType::F32, &Device::Cpu)?;

        // >= 16-token shared state prefix using synthetic vocab tokens
        let state = Value::String(
            "State Check Healthy Passed Failed Check Healthy Passed Failed Check Healthy Passed Failed Check Healthy Passed Failed".into(),
        );
        let q_noul_instr = Value::String("Healthy".into());
        let crit_t = Value::String("Passed".into());
        let crit_f = Value::String("Failed".into());

        let (_, mut noul_tf_passes) = rt.prepare_noul_passes(
            &state,
            Some(&q_noul_instr),
            Some(&crit_t),
            Some(&crit_f),
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let (_, mut noul_ft_passes) = rt.prepare_noul_passes(
            &state,
            Some(&q_noul_instr),
            Some(&crit_t),
            Some(&crit_f),
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let noul_tf = noul_tf_passes.remove(0);
        let noul_ft = noul_ft_passes.remove(0);

        let mut choice_crit = IndexMap::new();
        choice_crit.insert("angry".into(), Some(Value::String("Failed".into())));
        choice_crit.insert("calm".into(), Some(Value::String("Passed".into())));
        let (_, mut choice_passes) = rt.prepare_choice_passes(
            &state,
            Some(&Value::String("Check".into())),
            &choice_crit,
            1,
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let choice_p = choice_passes.remove(0);

        let (_, mut score_passes) = rt.prepare_score_passes(
            &state,
            Some(&Value::String("Locate".into())),
            &[Value::String("low".into()), Value::String("high".into())],
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let score_p = score_passes.remove(0);

        // SideQuestions added to stress isolation under shared-state packing
        let (_, mut side1_passes) = rt.prepare_noul_passes(
            &state,
            Some(&Value::String("Broken".into())),
            Some(&Value::String("yes".into())),
            Some(&Value::String("no".into())),
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let side1 = side1_passes.remove(0);
        let (_, mut side2_passes) = rt.prepare_noul_passes(
            &state,
            Some(&Value::String("Audio".into())),
            Some(&Value::String("true".into())),
            Some(&Value::String("false".into())),
            256,
            OverflowPolicy::Truncate,
            None,
        )?;
        let side2 = side2_passes.remove(0);

        let run_shared = |group: &[SequencePass]| -> Result<Vec<Vec<f32>>> {
            let earliest_span = group
                .iter()
                .map(|p| p.q_span.0)
                .chain(group.iter().flat_map(|p| p.o_spans.iter().map(|&(s, _)| s)))
                .min()
                .unwrap_or(0);
            let min_len = group
                .iter()
                .map(|p| p.input_ids.len().saturating_sub(1))
                .min()
                .unwrap_or(0)
                .min(earliest_span);
            let mut lcp = 0usize;
            while lcp < min_len && group.iter().all(|p| p.input_ids[lcp] == group[0].input_ids[lcp]) {
                lcp += 1;
            }
            assert!(lcp >= 16, "expected shared prefix >= 16 tokens, got {lcp}");
            let prefix = &group[0].input_ids[..lcp];
            let suffixes: Vec<&[u32]> = group.iter().map(|p| &p.input_ids[lcp..]).collect();
            let packed = rt
                .text_model
                .forward_shared_state_packed(prefix, &suffixes, &rt.selected_indices)?;
            let q_spans: Vec<(usize, usize)> = group.iter().map(|p| p.q_span).collect();
            let o_spans: Vec<Vec<(usize, usize)>> = group.iter().map(|p| p.o_spans.clone()).collect();
            let q_types: Vec<usize> = group.iter().map(|p| p.q_type_id).collect();
            rt.head.score_packed_batch(&packed, &q_spans, &o_spans, &q_types)
        };

        let standalone_noul = rt.score_batch(&[noul_tf.clone()], false)?.remove(0);
        let standalone_choice = rt.score_batch(&[choice_p.clone()], false)?.remove(0);
        let standalone_score = rt.score_batch(&[score_p.clone()], false)?.remove(0);

        let base_logits = run_shared(&[noul_tf.clone(), noul_ft.clone(), choice_p.clone(), score_p.clone()])?;
        let side_logits = run_shared(&[
            noul_tf.clone(),
            choice_p.clone(),
            score_p.clone(),
            side1,
            side2,
        ])?;
        let reordered_logits = run_shared(&[score_p.clone(), noul_tf.clone(), choice_p.clone()])?;

        let assert_close = |a: &[f32], b: &[f32], label: &str| {
            assert_eq!(a.len(), b.len(), "{label}: len mismatch");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                // Synthetic model runs in BF16, so packed vs single GEMM accumulation differs by up to ~3e-3 (matching eg2_text's 5e-3 bound).
                assert!(
                    (x - y).abs() < 5e-3,
                    "{label}[{i}] shared-state isolation drift: {x} vs {y}"
                );
            }
        };

        assert_close(&base_logits[0], &standalone_noul, "base_noul_tf_vs_standalone");
        assert_close(&base_logits[1], &standalone_noul, "base_noul_ft_vs_noul_tf");
        assert_close(&base_logits[2], &standalone_choice, "base_choice_vs_standalone");
        assert_close(&base_logits[3], &standalone_score, "base_score_vs_standalone");

        assert_close(&side_logits[0], &standalone_noul, "with_side_noul_vs_standalone");
        assert_close(&side_logits[1], &standalone_choice, "with_side_choice_vs_standalone");
        assert_close(&side_logits[2], &standalone_score, "with_side_score_vs_standalone");

        assert_close(&reordered_logits[0], &standalone_score, "reordered_score_vs_standalone");
        assert_close(&reordered_logits[1], &standalone_noul, "reordered_noul_vs_standalone");
        assert_close(&reordered_logits[2], &standalone_choice, "reordered_choice_vs_standalone");

        // Modality-aware calibration parity across score_batch(calibrate=true vs false)
        let make_media = |use_vision: bool, use_audio: bool| -> Option<Arc<MediaContext>> {
            if !use_vision && !use_audio {
                return None;
            }
            Some(Arc::new(MediaContext {
                prefix: None,
                prefix_len: 0,
                vis_grids: None,
                vis_proj_shapes: None,
                vis_pooled: None,
                box_static_feats: std::sync::Arc::new(std::sync::OnceLock::new()),
                aud_seq: None,
                eg2_image_embeds: Vec::new(),
                eg2_audio_embeds: Vec::new(),
                use_vision,
                use_audio,
            }))
        };

        for (use_vision, use_audio, exp_a, exp_b) in [
            (false, false, [0.3_f32, -0.2, 0.4], [0.05_f32, 0.0, 0.0]),
            (true, false, [0.7_f32, 0.1, -0.3], [0.1_f32, 0.05, 0.0]),
            (false, true, [-0.4_f32, 0.25, 0.6], [0.0_f32, -0.05, 0.0]),
            (true, true, [0.9_f32, 0.5, 0.8], [0.15_f32, 0.0, 0.0]),
        ] {
            let mut p = noul_tf.clone();
            p.media = make_media(use_vision, use_audio);
            let raw = rt.score_batch(std::slice::from_ref(&p), false)?.remove(0);
            let cal = rt.score_batch(std::slice::from_ref(&p), true)?.remove(0);
            let mut expected = raw.clone();
            crate::model::apply_type_calibrator(&mut expected, p.q_type_id, &exp_a, &exp_b);
            assert_close(
                &cal,
                &expected,
                &format!("modality_calibrator(v={use_vision},a={use_audio})"),
            );
        }
        Ok(())
    }
}
