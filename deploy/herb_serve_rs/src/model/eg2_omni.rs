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
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use indexmap::IndexMap;
use serde_json::Value;
use std::path::Path;
use tokenizers::Tokenizer;

use crate::config::{Eg2BackboneConfig, Eg2Config, ModelFiles};
use crate::model::eg2_text::Eg2TextModel;
use crate::model::head::HybridSetAttentionHead;
use crate::model::{apply_type_calibrator, vec_to_cal3};
use crate::render::{softmax_f32, Eg2PromptRenderer, QTYPE_CHOICE, QTYPE_NOUL, QTYPE_SCORE};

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
}
