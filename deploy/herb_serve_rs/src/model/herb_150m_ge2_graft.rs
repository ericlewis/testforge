//! Single-checkpoint `Herb-150M + EG2 Modal Encoders` graft (`herb_150m_ge2_graft`) runtime.
//!
//! Packs `Herb-150M` (`UltraBERT` `24L H=768`) + `HybridSetAttentionHead` + runtime-gated
//! `ModalityLoRA` + `gemma4_vision` (`167M`) + `vision_proj` + `gemma4_audio` (`305M`) +
//! `audio_proj` + `SpatialBoxHeadV3` + modality calibrators into one unified safetensors release.
//!
//! Pure-text requests (`has_media == false`) skip `gemma4_vision` / `gemma4_audio` completely
//! and pass `adapter_name = None` through `UltrabertBackbone`'s `TaskLoRALinear` layers ->
//! **0 LoRA compute and exact `0.000000` max abs diff** vs standalone `Herb-150M`.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::config::Herb150mGe2GraftConfig;
use crate::media::PreprocessedImage;
use crate::model::eg2_audio::Eg2AudioModel;
use crate::model::eg2_vision::Eg2VisionModel;
use crate::model::head::HybridSetAttentionHead;
use crate::model::lora::ModalityLoRAConfig;
use crate::model::omni_v3::{compute_spatial_box_grid, SpatialBoxHeadV3};
use crate::model::ultrabert::UltrabertBackbone;
use crate::render::MediaContext;

/// Encoded multimodal tower bundle (`gemma4_vision` + `vision_proj` and `gemma4_audio` + `audio_proj`)
/// held on [`HerbEngine`](crate::model::HerbEngine) for `ModelFamily::Herb150mGe2Graft`.
pub struct Herb150mGe2GraftMedia {
    pub vision_model: Eg2VisionModel,
    pub audio_model: Eg2AudioModel,
    pub img_start_embed: Tensor,
    pub img_end_embed: Tensor,
    pub aud_start_embed: Tensor,
    pub aud_end_embed: Tensor,
    pub vision_encode_count: AtomicUsize,
    pub audio_encode_count: AtomicUsize,
    pub device: Device,
    pub dtype: DType,
}

impl Herb150mGe2GraftMedia {
    pub fn vision_encode_count(&self) -> usize {
        self.vision_encode_count.load(Ordering::Relaxed)
    }

    pub fn audio_encode_count(&self) -> usize {
        self.audio_encode_count.load(Ordering::Relaxed)
    }

    /// Encode preprocessed images & audio spectrograms into a [`MediaContext`] compatible
    /// with `UltrabertBackbone` prefix/inline injection and `SpatialBoxHeadV3`.
    pub fn encode_media_batch(
        &self,
        jobs: &[(&[PreprocessedImage], &[(Vec<f32>, usize, usize)])],
        out_dtype: DType,
    ) -> Result<Vec<Option<Arc<MediaContext>>>> {
        let mut results = Vec::with_capacity(jobs.len());
        let p = self.vision_model.config.patch_size_or_default();
        let patch_dim = 3 * p * p;
        let k = self.vision_model.config.pooling_kernel_size.max(1);

        for &(imgs, auds) in jobs {
            if imgs.is_empty() && auds.is_empty() {
                results.push(None);
                continue;
            }
            let use_vision = !imgs.is_empty();
            let use_audio = !auds.is_empty();

            let mut prefix_parts: Vec<Tensor> = Vec::new();
            let mut vis_grids = Vec::with_capacity(imgs.len());
            let mut vis_proj_shapes = Vec::with_capacity(imgs.len());

            if use_vision {
                let st = self.img_start_embed.to_dtype(out_dtype)?;
                let en = self.img_end_embed.to_dtype(out_dtype)?;
                let mut v_chunks = Vec::with_capacity(imgs.len());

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
                    let grid = *vis_out.grids.first().context("empty graft vision output")?;
                    let pre = vis_out
                        .pre_pool_patches
                        .into_iter()
                        .next()
                        .context("missing graft pre_pool_patches")?;
                    let proj = vis_out
                        .projected_vision_embeds
                        .into_iter()
                        .next()
                        .context("missing graft projected_vision_embeds")?
                        .to_dtype(out_dtype)?;
                    let _ = compute_spatial_box_grid(im.hp, im.wp, k)?;
                    vis_grids.push((pre, grid.hp, grid.wp));
                    vis_proj_shapes.push((grid.hg, grid.wg, grid.pooled_token_count()));
                    v_chunks.push(Tensor::cat(&[st.clone(), proj, en.clone()], 0)?);
                }
                prefix_parts.push(Tensor::cat(&v_chunks, 0)?);
            }

            if use_audio {
                let st = self.aud_start_embed.to_dtype(out_dtype)?;
                let en = self.aud_end_embed.to_dtype(out_dtype)?;
                let mut a_chunks = Vec::with_capacity(auds.len());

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
                        .context("missing graft valid_audio_embeds")?
                        .to_dtype(out_dtype)?;
                    a_chunks.push(Tensor::cat(&[st.clone(), emb, en.clone()], 0)?);
                }
                prefix_parts.push(Tensor::cat(&a_chunks, 0)?);
            }

            let prefix = Tensor::cat(&prefix_parts, 0)?;
            let prefix_len = prefix.dim(0)?;
            results.push(Some(Arc::new(MediaContext {
                prefix: Some(prefix),
                prefix_len,
                vis_grids: (!vis_grids.is_empty()).then_some(vis_grids),
                vis_proj_shapes: (!vis_proj_shapes.is_empty()).then_some(vis_proj_shapes),
                vis_pooled: None,
                box_static_feats: Arc::new(std::sync::OnceLock::new()),
                aud_seq: None,
                eg2_image_embeds: Vec::new(),
                eg2_audio_embeds: Vec::new(),
                use_vision,
                use_audio,
            })));
        }
        Ok(results)
    }
}

/// Complete loaded runtime components for a single-checkpoint `herb_150m_ge2_graft` bundle.
pub struct Herb150mGe2GraftLoaded {
    pub backbone: UltrabertBackbone,
    pub head: HybridSetAttentionHead,
    pub media: Herb150mGe2GraftMedia,
    pub box_head_v3: Option<SpatialBoxHeadV3>,
    pub modality_lora_loaded: bool,
    pub cal_a: [f32; 3],
    pub cal_b: [f32; 3],
    pub vision_cal_a: [f32; 3],
    pub vision_cal_b: [f32; 3],
    pub audio_cal_a: [f32; 3],
    pub audio_cal_b: [f32; 3],
    pub omni_cal_a: [f32; 3],
    pub omni_cal_b: [f32; 3],
}

fn load_boundary_embed_or_token_fallback(
    hidden_size: usize,
    candidates: &[&str],
    vb: &VarBuilder,
    backbone: &UltrabertBackbone,
    fallback_token_id: u32,
) -> Result<Tensor> {
    for &key in candidates {
        if vb.contains_tensor(key) {
            if let Ok(t) = vb.get((1, 1, hidden_size), key) {
                return Ok(t.squeeze(0)?);
            }
            if let Ok(t) = vb.get((1, hidden_size), key) {
                return Ok(t);
            }
            if let Ok(t) = vb.get(hidden_size, key) {
                return Ok(t.unsqueeze(0)?);
            }
        }
    }
    backbone.embed_ids(&[fallback_token_id])
}

fn read_cal3_or_default(cal_vb: &VarBuilder, key: &str, fallback: &[f32]) -> [f32; 3] {
    let mut out = [0.0_f32; 3];
    for (dst, &src) in out.iter_mut().zip(fallback.iter()) {
        *dst = src;
    }
    if cal_vb.contains_tensor(key) {
        if let Ok(t) = cal_vb
            .get(3, key)
            .or_else(|_| cal_vb.get((1, 3), key).and_then(|v| v.squeeze(0)))
        {
            if let Ok(vec) = t.to_dtype(DType::F32).and_then(|v| v.to_vec1::<f32>()) {
                if vec.len() == 3 {
                    out.copy_from_slice(&vec);
                }
            }
        }
    }
    out
}

impl Herb150mGe2GraftLoaded {
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_vb(
        cfg: &Herb150mGe2GraftConfig,
        vb: VarBuilder,
        vb_f32: VarBuilder,
        max_pos: usize,
        dtype: DType,
        device: &Device,
        fallback_boundary_id: u32,
    ) -> Result<Self> {
        cfg.validate()?;

        let mut backbone = UltrabertBackbone::load(&cfg.text_config, vb.clone(), max_pos, dtype, device)
            .context("loading graft UltraBERT trunk")?;

        let lora_cfg = cfg
            .modality_lora
            .clone()
            .unwrap_or_else(ModalityLoRAConfig::default);
        let attached_lora = backbone
            .attach_modality_lora(&lora_cfg, &vb)
            .context("loading graft ModalityLoRA weights")?;
        let modality_lora_loaded = attached_lora > 0;

        let head_vb = if vb_f32.contains_tensor("head.lin_readout.weight") {
            vb_f32.pp("head")
        } else {
            vb_f32.clone()
        };
        let head = HybridSetAttentionHead::load(&cfg.head_config, head_vb, device)
            .context("loading graft HybridSetAttentionHead")?;

        let vision_model = Eg2VisionModel::load_with_tower_and_proj(
            &cfg.vision_config,
            cfg.text_config.hidden_size,
            vb.pp("gemma4_vision"),
            vb.pp("vision_proj"),
        )
        .context("loading graft gemma4_vision + vision_proj")?;

        let audio_model = Eg2AudioModel::load_with_tower_and_proj(
            &cfg.audio_config,
            cfg.text_config.hidden_size,
            vb.pp("gemma4_audio"),
            vb.pp("audio_proj"),
        )
        .context("loading graft gemma4_audio + audio_proj")?;

        let box_head_v3 = if cfg.has_box_head && vb_f32.contains_tensor("box_head.ctx_proj.1.weight") {
            Some(
                SpatialBoxHeadV3::load(
                    cfg.vision_config.hidden_size,
                    cfg.text_config.hidden_size,
                    cfg.box_head_dim,
                    vb_f32.pp("box_head"),
                )
                .context("loading graft SpatialBoxHeadV3")?,
            )
        } else {
            None
        };

        let h = cfg.text_config.hidden_size;
        let img_start_embed = load_boundary_embed_or_token_fallback(
            h,
            &["img_start_embed", "vision_proj.img_start_embed", "vision_proj.start_embed"],
            &vb,
            &backbone,
            fallback_boundary_id,
        )?;
        let img_end_embed = load_boundary_embed_or_token_fallback(
            h,
            &["img_end_embed", "vision_proj.img_end_embed", "vision_proj.end_embed"],
            &vb,
            &backbone,
            fallback_boundary_id,
        )?;
        let aud_start_embed = load_boundary_embed_or_token_fallback(
            h,
            &["aud_start_embed", "audio_proj.aud_start_embed", "audio_proj.start_embed"],
            &vb,
            &backbone,
            fallback_boundary_id,
        )?;
        let aud_end_embed = load_boundary_embed_or_token_fallback(
            h,
            &["aud_end_embed", "audio_proj.aud_end_embed", "audio_proj.end_embed"],
            &vb,
            &backbone,
            fallback_boundary_id,
        )?;

        let cal_vb = vb_f32.pp("modality_cal");
        let cal_a = read_cal3_or_default(&cal_vb, "cal_a", &cfg.decision_config.cal_a);
        let cal_b = read_cal3_or_default(&cal_vb, "cal_b", &cfg.decision_config.cal_b);
        let vision_cal_a = read_cal3_or_default(&cal_vb, "vision_cal_a", &cfg.vision_cal_a);
        let vision_cal_b = read_cal3_or_default(&cal_vb, "vision_cal_b", &cfg.vision_cal_b);
        let audio_cal_a = read_cal3_or_default(&cal_vb, "audio_cal_a", &cfg.audio_cal_a);
        let audio_cal_b = read_cal3_or_default(&cal_vb, "audio_cal_b", &cfg.audio_cal_b);
        let omni_cal_a = read_cal3_or_default(&cal_vb, "omni_cal_a", &cfg.omni_cal_a);
        let omni_cal_b = read_cal3_or_default(&cal_vb, "omni_cal_b", &cfg.omni_cal_b);

        Ok(Self {
            backbone,
            head,
            media: Herb150mGe2GraftMedia {
                vision_model,
                audio_model,
                img_start_embed,
                img_end_embed,
                aud_start_embed,
                aud_end_embed,
                vision_encode_count: AtomicUsize::new(0),
                audio_encode_count: AtomicUsize::new(0),
                device: device.clone(),
                dtype,
            },
            box_head_v3,
            modality_lora_loaded,
            cal_a,
            cal_b,
            vision_cal_a,
            vision_cal_b,
            audio_cal_a,
            audio_cal_b,
            omni_cal_a,
            omni_cal_b,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelFamily;
    use crate::model::HerbEngine;
    use crate::render::{prepare_choice_passes, prepare_noul_passes, prepare_score_passes, OverflowPolicy};
    use indexmap::IndexMap;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::io::Cursor;
    use std::path::Path;

    fn det_tensor(shape: Vec<usize>, seed: f32, dev: &Device) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|i| (((i as f32 + 1.0) * 0.17 + seed).sin()) * 0.08)
            .collect();
        Ok(Tensor::from_vec(v, shape, dev)?)
    }

    fn write_wordlevel_tokenizer(dir: &Path, vocab: usize) -> Result<()> {
        let words = [
            "<pad>", "<eos>", "<bos>", "<unk>", "true", "false", "yes", "no", "red", "blue",
            "low", "high", "State", "Question", "Options", "Passed", "Failed", "Healthy",
            "Broken", "Locate", "box", "image", "audio", "<img_0>",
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
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":"<bos>","sep_token":"<eos>","pad_token":"<pad>"}"#,
        )?;
        Ok(())
    }

    fn build_tiny_ultrabert_and_head_tensors(
        prefix: &str,
        head_prefix: &str,
        vocab: usize,
        h: usize,
        inter: usize,
        n_layers: usize,
        heads: usize,
        head_dim: usize,
        width: usize,
        sab_ffn: usize,
        dev: &Device,
    ) -> Result<(HashMap<String, Tensor>, HashMap<String, Tensor>)> {
        let mut bb = HashMap::new();
        let tp = |suffix: &str| {
            if prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{prefix}.{suffix}")
            }
        };
        bb.insert(tp("embed_tokens.weight"), det_tensor(vec![vocab, h], 0.1, dev)?);
        bb.insert(tp("norm.weight"), Tensor::ones(h, DType::F32, dev)?);
        let q_out = heads * head_dim;
        for i in 0..n_layers {
            let lp = tp(&format!("layers.{i}"));
            bb.insert(format!("{lp}.input_layernorm.weight"), Tensor::ones(h, DType::F32, dev)?);
            bb.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                Tensor::ones(h, DType::F32, dev)?,
            );
            bb.insert(format!("{lp}.self_attn.q_proj.weight"), det_tensor(vec![q_out, h], i as f32 + 1.0, dev)?);
            bb.insert(format!("{lp}.self_attn.k_proj.weight"), det_tensor(vec![q_out, h], i as f32 + 2.0, dev)?);
            bb.insert(format!("{lp}.self_attn.v_proj.weight"), det_tensor(vec![q_out, h], i as f32 + 3.0, dev)?);
            bb.insert(format!("{lp}.self_attn.o_proj.weight"), det_tensor(vec![h, q_out], i as f32 + 4.0, dev)?);
            bb.insert(format!("{lp}.mlp.gate_proj.weight"), det_tensor(vec![inter, h], i as f32 + 5.0, dev)?);
            bb.insert(format!("{lp}.mlp.up_proj.weight"), det_tensor(vec![inter, h], i as f32 + 6.0, dev)?);
            bb.insert(format!("{lp}.mlp.down_proj.weight"), det_tensor(vec![h, inter], i as f32 + 7.0, dev)?);
        }

        let mut hd = HashMap::new();
        let hp = |suffix: &str| {
            if head_prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{head_prefix}.{suffix}")
            }
        };
        let n_sel = 2usize; // stride 2 on 4 layers -> [1, 3]
        hd.insert(
            hp("scalar_mix.layer_logits"),
            Tensor::from_vec(vec![-0.25f32, 0.25, -0.1, 0.1, 0.0, 0.3], (3, n_sel), dev)?,
        );
        hd.insert(
            hp("scalar_mix.gamma"),
            Tensor::from_vec(vec![1.05f32, 1.0, 0.95], 3, dev)?,
        );
        for i in 0..n_sel {
            hd.insert(hp(&format!("scalar_mix.norms.{i}.weight")), Tensor::ones(h, DType::F32, dev)?);
        }
        hd.insert(hp("span_pool.q_query"), det_tensor(vec![h], 10.1, dev)?);
        hd.insert(hp("span_pool.o_query"), det_tensor(vec![h], 10.2, dev)?);
        hd.insert(hp("q_proj.weight"), det_tensor(vec![width, h], 11.1, dev)?);
        hd.insert(hp("o_proj.weight"), det_tensor(vec![width, h], 11.2, dev)?);
        hd.insert(hp("rank_mlp.0.weight"), det_tensor(vec![width / 2, 2], 12.1, dev)?);
        hd.insert(hp("rank_mlp.0.bias"), Tensor::zeros(width / 2, DType::F32, dev)?);
        hd.insert(hp("rank_mlp.2.weight"), det_tensor(vec![width, width / 2], 12.2, dev)?);
        hd.insert(hp("rank_mlp.2.bias"), Tensor::zeros(width, DType::F32, dev)?);
        hd.insert(hp("rank_gate"), Tensor::new(0.25f32, dev)?);
        hd.insert(hp("sab.norm1.weight"), Tensor::ones(width, DType::F32, dev)?);
        hd.insert(hp("sab.qkv.weight"), det_tensor(vec![3 * width, width], 13.1, dev)?);
        hd.insert(hp("sab.out_proj.weight"), det_tensor(vec![width, width], 13.2, dev)?);
        hd.insert(hp("sab.norm2.weight"), Tensor::ones(width, DType::F32, dev)?);
        hd.insert(hp("sab.ffn_in.weight"), det_tensor(vec![sab_ffn, width], 13.3, dev)?);
        hd.insert(hp("sab.ffn_out.weight"), det_tensor(vec![width, sab_ffn], 13.4, dev)?);
        hd.insert(hp("lin_norm.weight"), Tensor::ones(width, DType::F32, dev)?);
        hd.insert(hp("lin_readout.weight"), det_tensor(vec![1, width], 14.1, dev)?);
        hd.insert(hp("log_scale"), Tensor::from_vec(vec![2.0f32, 2.0, 2.0], 3, dev)?);
        hd.insert(hp("card_slope"), Tensor::zeros(3, DType::F32, dev)?);
        hd.insert(hp("lin_gate"), Tensor::from_vec(vec![0.25f32, 0.25, 0.25], 3, dev)?);
        Ok((bb, hd))
    }

    fn insert_synthetic_graft_modal_and_box(
        map: &mut HashMap<String, Tensor>,
        h: usize,
        inter: usize,
        n_layers: usize,
        vis_d: usize,
        vis_inter: usize,
        aud_d: usize,
        aud_out: usize,
        d_b: usize,
        lora_rank: usize,
        dev: &Device,
    ) -> Result<()> {
        // Non-zero ModalityLoRA weights across all layers so pure-text fast path must skip them.
        for i in 0..n_layers {
            for (parent, proj, in_f, out_f) in [
                ("self_attn", "q_proj", h, h),
                ("self_attn", "k_proj", h, h),
                ("self_attn", "v_proj", h, h),
                ("self_attn", "o_proj", h, h),
                ("mlp", "gate_proj", h, inter),
                ("mlp", "up_proj", h, inter),
                ("mlp", "down_proj", inter, h),
            ] {
                let p = format!("ultrabase.layers.{i}.{parent}.{proj}");
                map.insert(format!("{p}.lora_A"), det_tensor(vec![lora_rank, in_f], 21.0 + i as f32, dev)?);
                map.insert(format!("{p}.lora_B"), det_tensor(vec![out_f, lora_rank], 31.0 + i as f32, dev)?);
            }
        }

        // gemma4_vision (1L, patch_size=4, pooling_kernel_size=3) + vision_proj
        let p_dim = 3 * 4 * 4;
        map.insert("gemma4_vision.patch_embedder.input_proj.weight".into(), det_tensor(vec![vis_d, p_dim], 40.1, dev)?);
        map.insert("gemma4_vision.patch_embedder.position_embedding_table".into(), det_tensor(vec![2, 64, vis_d], 40.2, dev)?);
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            map.insert(format!("gemma4_vision.encoder.layers.0.{nm}.weight"), Tensor::ones(vis_d, DType::F32, dev)?);
        }
        map.insert("gemma4_vision.encoder.layers.0.self_attn.q_norm.weight".into(), Tensor::ones(8, DType::F32, dev)?);
        map.insert("gemma4_vision.encoder.layers.0.self_attn.k_norm.weight".into(), Tensor::ones(8, DType::F32, dev)?);
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            map.insert(
                format!("gemma4_vision.encoder.layers.0.self_attn.{proj}.linear.weight"),
                det_tensor(vec![vis_d, vis_d], 41.1, dev)?,
            );
        }
        map.insert("gemma4_vision.encoder.layers.0.mlp.gate_proj.linear.weight".into(), det_tensor(vec![vis_inter, vis_d], 41.2, dev)?);
        map.insert("gemma4_vision.encoder.layers.0.mlp.up_proj.linear.weight".into(), det_tensor(vec![vis_inter, vis_d], 41.3, dev)?);
        map.insert("gemma4_vision.encoder.layers.0.mlp.down_proj.linear.weight".into(), det_tensor(vec![vis_d, vis_inter], 41.4, dev)?);
        map.insert("vision_proj.weight".into(), det_tensor(vec![h, vis_d], 42.1, dev)?);

        // gemma4_audio (1L Conformer, clipped linear=false for compact synthetic graph) + audio_proj
        map.insert("gemma4_audio.subsample_conv_projection.layer0.conv.weight".into(), det_tensor(vec![128, 1, 3, 3], 50.1, dev)?);
        map.insert("gemma4_audio.subsample_conv_projection.layer0.norm.weight".into(), Tensor::ones(128, DType::F32, dev)?);
        map.insert("gemma4_audio.subsample_conv_projection.layer1.conv.weight".into(), det_tensor(vec![4, 128, 3, 3], 50.2, dev)?);
        map.insert("gemma4_audio.subsample_conv_projection.layer1.norm.weight".into(), Tensor::ones(4, DType::F32, dev)?);
        map.insert("gemma4_audio.subsample_conv_projection.input_proj_linear.weight".into(), det_tensor(vec![aud_d, 128], 50.3, dev)?);
        for ff in ["feed_forward1", "feed_forward2"] {
            map.insert(format!("gemma4_audio.layers.0.{ff}.pre_layer_norm.weight"), Tensor::ones(aud_d, DType::F32, dev)?);
            map.insert(format!("gemma4_audio.layers.0.{ff}.post_layer_norm.weight"), Tensor::ones(aud_d, DType::F32, dev)?);
            map.insert(format!("gemma4_audio.layers.0.{ff}.ffw_layer_1.linear.weight"), det_tensor(vec![aud_d * 4, aud_d], 51.1, dev)?);
            map.insert(format!("gemma4_audio.layers.0.{ff}.ffw_layer_2.linear.weight"), det_tensor(vec![aud_d, aud_d * 4], 51.2, dev)?);
        }
        map.insert("gemma4_audio.layers.0.norm_pre_attn.weight".into(), Tensor::ones(aud_d, DType::F32, dev)?);
        map.insert("gemma4_audio.layers.0.norm_post_attn.weight".into(), Tensor::ones(aud_d, DType::F32, dev)?);
        map.insert("gemma4_audio.layers.0.norm_out.weight".into(), Tensor::ones(aud_d, DType::F32, dev)?);
        map.insert("gemma4_audio.layers.0.self_attn.per_dim_scale".into(), Tensor::ones(8, DType::F32, dev)?);
        for nm in ["q_proj", "k_proj", "v_proj", "post"] {
            map.insert(
                format!("gemma4_audio.layers.0.self_attn.{nm}.linear.weight"),
                det_tensor(vec![aud_d, aud_d], 52.1, dev)?,
            );
        }
        map.insert(
            "gemma4_audio.layers.0.self_attn.relative_k_proj.weight".into(),
            det_tensor(vec![aud_d, aud_d], 52.2, dev)?,
        );
        map.insert("gemma4_audio.layers.0.lconv1d.pre_layer_norm.weight".into(), Tensor::ones(aud_d, DType::F32, dev)?);
        map.insert("gemma4_audio.layers.0.lconv1d.linear_start.linear.weight".into(), det_tensor(vec![aud_d * 2, aud_d], 53.1, dev)?);
        map.insert("gemma4_audio.layers.0.lconv1d.depthwise_conv1d.weight".into(), det_tensor(vec![aud_d, 1, 5], 53.2, dev)?);
        map.insert("gemma4_audio.layers.0.lconv1d.conv_norm.weight".into(), Tensor::ones(aud_d, DType::F32, dev)?);
        map.insert("gemma4_audio.layers.0.lconv1d.linear_end.linear.weight".into(), det_tensor(vec![aud_d, aud_d], 53.3, dev)?);
        map.insert("gemma4_audio.output_proj.weight".into(), det_tensor(vec![aud_out, aud_d], 54.1, dev)?);
        map.insert("gemma4_audio.output_proj.bias".into(), Tensor::zeros(aud_out, DType::F32, dev)?);
        map.insert("audio_proj.weight".into(), det_tensor(vec![h, aud_out], 54.2, dev)?);

        // SpatialBoxHeadV3 (`box_head.*`)
        map.insert("box_head.ctx_proj.0.weight".into(), Tensor::ones(h, DType::F32, dev)?);
        map.insert("box_head.ctx_proj.0.bias".into(), Tensor::zeros(h, DType::F32, dev)?);
        map.insert("box_head.ctx_proj.1.weight".into(), det_tensor(vec![d_b, h], 60.1, dev)?);
        map.insert("box_head.ctx_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.coarse_coord_proj.0.weight".into(), det_tensor(vec![d_b, 4], 60.2, dev)?);
        map.insert("box_head.coarse_coord_proj.0.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.coarse_coord_proj.2.weight".into(), det_tensor(vec![d_b, d_b], 60.3, dev)?);
        map.insert("box_head.coarse_coord_proj.2.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        for pfx in ["coarse_conv", "fpn_conv1", "fpn_conv2"] {
            map.insert(format!("box_head.{pfx}.dw.weight"), det_tensor(vec![d_b, 1, 3, 3], 61.0, dev)?);
            map.insert(format!("box_head.{pfx}.dw.bias"), Tensor::zeros(d_b, DType::F32, dev)?);
            map.insert(format!("box_head.{pfx}.gn.weight"), Tensor::ones(d_b, DType::F32, dev)?);
            map.insert(format!("box_head.{pfx}.gn.bias"), Tensor::zeros(d_b, DType::F32, dev)?);
            map.insert(format!("box_head.{pfx}.pw1.weight"), det_tensor(vec![d_b * 2, d_b, 1, 1], 61.1, dev)?);
            map.insert(format!("box_head.{pfx}.pw1.bias"), Tensor::zeros(d_b * 2, DType::F32, dev)?);
            map.insert(format!("box_head.{pfx}.pw2.weight"), det_tensor(vec![d_b, d_b * 2, 1, 1], 61.2, dev)?);
            map.insert(format!("box_head.{pfx}.pw2.bias"), Tensor::zeros(d_b, DType::F32, dev)?);
        }
        map.insert("box_head.vis_proj.0.weight".into(), Tensor::ones(vis_d, DType::F32, dev)?);
        map.insert("box_head.vis_proj.0.bias".into(), Tensor::zeros(vis_d, DType::F32, dev)?);
        map.insert("box_head.vis_proj.1.weight".into(), det_tensor(vec![d_b, vis_d], 62.1, dev)?);
        map.insert("box_head.vis_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.vis_raw_proj.weight".into(), det_tensor(vec![d_b, vis_d], 62.2, dev)?);
        map.insert("box_head.mag_proj.weight".into(), det_tensor(vec![d_b, 1], 62.3, dev)?);
        map.insert("box_head.mag_proj.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.hi_coord_proj.0.weight".into(), det_tensor(vec![d_b, 4], 62.4, dev)?);
        map.insert("box_head.hi_coord_proj.0.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.hi_coord_proj.2.weight".into(), det_tensor(vec![d_b, d_b], 62.5, dev)?);
        map.insert("box_head.hi_coord_proj.2.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.fpn_fuse.0.weight".into(), det_tensor(vec![d_b, d_b * 2, 1, 1], 63.1, dev)?);
        map.insert("box_head.fpn_fuse.0.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.fpn_fuse.1.weight".into(), Tensor::ones(d_b, DType::F32, dev)?);
        map.insert("box_head.fpn_fuse.1.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        let mask_mid = (d_b / 2).max(16);
        map.insert("box_head.mask_head.0.weight".into(), det_tensor(vec![mask_mid, d_b, 3, 3], 63.2, dev)?);
        map.insert("box_head.mask_head.0.bias".into(), Tensor::zeros(mask_mid, DType::F32, dev)?);
        map.insert("box_head.mask_head.1.weight".into(), Tensor::ones(mask_mid, DType::F32, dev)?);
        map.insert("box_head.mask_head.1.bias".into(), Tensor::zeros(mask_mid, DType::F32, dev)?);
        map.insert("box_head.mask_head.3.weight".into(), det_tensor(vec![1, mask_mid, 1, 1], 63.3, dev)?);
        map.insert("box_head.mask_head.3.bias".into(), Tensor::zeros(1, DType::F32, dev)?);
        for edge in ["x_head", "y_head"] {
            let e_in = d_b * 3 + 2;
            map.insert(format!("box_head.{edge}.0.weight"), Tensor::ones(e_in, DType::F32, dev)?);
            map.insert(format!("box_head.{edge}.0.bias"), Tensor::zeros(e_in, DType::F32, dev)?);
            map.insert(format!("box_head.{edge}.1.weight"), det_tensor(vec![d_b, e_in], 64.1, dev)?);
            map.insert(format!("box_head.{edge}.1.bias"), Tensor::zeros(d_b, DType::F32, dev)?);
            map.insert(format!("box_head.{edge}.3.weight"), det_tensor(vec![4, d_b], 64.2, dev)?);
            map.insert(format!("box_head.{edge}.3.bias"), Tensor::zeros(4, DType::F32, dev)?);
        }
        map.insert("box_head.summary_proj.0.weight".into(), Tensor::ones(h, DType::F32, dev)?);
        map.insert("box_head.summary_proj.0.bias".into(), Tensor::zeros(h, DType::F32, dev)?);
        map.insert("box_head.summary_proj.1.weight".into(), det_tensor(vec![d_b, h], 65.1, dev)?);
        map.insert("box_head.summary_proj.1.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        let c_in = d_b * 2 + 10;
        map.insert("box_head.conf_head.0.weight".into(), Tensor::ones(c_in, DType::F32, dev)?);
        map.insert("box_head.conf_head.0.bias".into(), Tensor::zeros(c_in, DType::F32, dev)?);
        map.insert("box_head.conf_head.1.weight".into(), det_tensor(vec![d_b, c_in], 65.2, dev)?);
        map.insert("box_head.conf_head.1.bias".into(), Tensor::zeros(d_b, DType::F32, dev)?);
        map.insert("box_head.conf_head.3.weight".into(), det_tensor(vec![1, d_b], 65.3, dev)?);
        map.insert("box_head.conf_head.3.bias".into(), Tensor::zeros(1, DType::F32, dev)?);

        // Modality calibration overrides (`modality_cal.*`; [choice=0, score=1, noul=2])
        map.insert("modality_cal.cal_a".into(), Tensor::from_vec(vec![0.1f32, 0.15, 0.2], 3, dev)?);
        map.insert("modality_cal.cal_b".into(), Tensor::from_vec(vec![0.0f32, 0.0, 0.0], 3, dev)?);
        map.insert("modality_cal.vision_cal_a".into(), Tensor::from_vec(vec![0.4f32, 0.5, 0.6], 3, dev)?);
        map.insert("modality_cal.vision_cal_b".into(), Tensor::from_vec(vec![0.0f32, 0.0, 0.0], 3, dev)?);
        map.insert("modality_cal.audio_cal_a".into(), Tensor::from_vec(vec![0.7f32, 0.8, 0.9], 3, dev)?);
        map.insert("modality_cal.audio_cal_b".into(), Tensor::from_vec(vec![0.0f32, 0.0, 0.0], 3, dev)?);
        map.insert("modality_cal.omni_cal_a".into(), Tensor::from_vec(vec![1.0f32, 1.1, 1.2], 3, dev)?);
        map.insert("modality_cal.omni_cal_b".into(), Tensor::from_vec(vec![0.0f32, 0.0, 0.0], 3, dev)?);
        Ok(())
    }

    fn tiny_png_bytes(w: u32, h: u32) -> Result<Vec<u8>> {
        let mut img = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(
                    x,
                    y,
                    image::Rgb([((x * 19 + 11) % 255) as u8, ((y * 23 + 37) % 255) as u8, 128]),
                );
            }
        }
        let mut bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)?;
        Ok(bytes)
    }

    #[test]
    fn test_herb_150m_ge2_graft_runtime_bit_invariant_text_and_multimodal() -> Result<()> {
        let dev = Device::Cpu;
        let (vocab, h, inter, n_layers, heads, head_dim) = (64, 16, 32, 4, 2, 8);
        let (width, sab_ffn) = (16, 32);
        let (vis_d, vis_inter, aud_d, aud_out, d_b, lora_rank) = (16, 32, 16, 24, 16, 4);

        let (bb_text, hd_text) = build_tiny_ultrabert_and_head_tensors(
            "",
            "",
            vocab,
            h,
            inter,
            n_layers,
            heads,
            head_dim,
            width,
            sab_ffn,
            &dev,
        )?;
        let (mut graft_tensors, hd_graft) = build_tiny_ultrabert_and_head_tensors(
            "ultrabase",
            "head",
            vocab,
            h,
            inter,
            n_layers,
            heads,
            head_dim,
            width,
            sab_ffn,
            &dev,
        )?;
        graft_tensors.extend(hd_graft);
        insert_synthetic_graft_modal_and_box(
            &mut graft_tensors,
            h,
            inter,
            n_layers,
            vis_d,
            vis_inter,
            aud_d,
            aud_out,
            d_b,
            lora_rank,
            &dev,
        )?;

        // Write standalone Herb-150M text dir + unified Herb-150M+GE2 graft dir sharing identical base weights.
        let text_dir = tempfile::tempdir()?;
        let graft_dir = tempfile::tempdir()?;
        write_wordlevel_tokenizer(text_dir.path(), vocab)?;
        write_wordlevel_tokenizer(graft_dir.path(), vocab)?;

        let ub_cfg = serde_json::json!({
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "attention_windows": [128, 128, null, 128],
            "bos_token_id": 2,
            "pad_token_id": 0
        });
        let head_cfg = serde_json::json!({
            "kind": "hybrid_sab",
            "hidden_size": h,
            "num_layers": n_layers,
            "width": width,
            "sab_heads": 2,
            "sab_ffn": sab_ffn,
            "scalar_mix_stride": 2,
            "use_scalar_mix": true,
            "per_type_scalar_mix": true
        });
        let dec_cfg = serde_json::json!({
            "backbone_id": "ericlewis/herb-150m",
            "release_date": "2026-12-05",
            "max_seq_len": 256,
            "cal_a": [0.1, 0.15, 0.2],
            "cal_b": [0.0, 0.0, 0.0]
        });
        std::fs::write(text_dir.path().join("config.json"), serde_json::to_string(&ub_cfg)?)?;
        std::fs::write(text_dir.path().join("joint_head_config.json"), serde_json::to_string(&head_cfg)?)?;
        std::fs::write(text_dir.path().join("decision_config.json"), serde_json::to_string(&dec_cfg)?)?;
        candle_core::safetensors::save(&bb_text, text_dir.path().join("model.safetensors"))?;
        candle_core::safetensors::save(&hd_text, text_dir.path().join("joint_head.safetensors"))?;

        let graft_cfg = serde_json::json!({
            "model_type": "herb_150m_ge2_graft",
            "architectures": ["Herb150mGe2GraftForDecisions"],
            "text_pure_bit_invariant": true,
            "has_vision": true,
            "has_audio": true,
            "has_box_head": true,
            "box_head_version": 3,
            "box_head_dim": d_b,
            "vision_projector_in_dim": vis_d,
            "vision_projector_out_dim": h,
            "audio_projector_in_dim": aud_out,
            "audio_projector_out_dim": h,
            "default_image_tokens": 2,
            "text_config": ub_cfg,
            "vision_config": {
                "hidden_size": vis_d,
                "intermediate_size": vis_inter,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "pooling_kernel_size": 3,
                "default_output_length": 2,
                "patch_size": 4,
                "position_embedding_size": 64
            },
            "audio_config": {
                "hidden_size": aud_d,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "output_proj_dims": aud_out,
                "conv_kernel_size": 5,
                "attention_chunk_size": 4,
                "attention_context_left": 5,
                "attention_context_right": 0,
                "attention_logit_cap": 50.0,
                "use_clipped_linears": false,
                "subsampling_conv_channels": [128, 4]
            },
            "head_config": head_cfg,
            "decision_config": dec_cfg,
            "modality_lora": {"rank": lora_rank, "alpha": 8.0},
            "vision_cal_a": [0.0, 0.0, 0.0],
            "vision_cal_b": [0.0, 0.0, 0.0],
            "audio_cal_a": [0.0, 0.0, 0.0],
            "audio_cal_b": [0.0, 0.0, 0.0],
            "omni_cal_a": [0.0, 0.0, 0.0],
            "omni_cal_b": [0.0, 0.0, 0.0]
        });
        std::fs::write(graft_dir.path().join("config.json"), serde_json::to_string(&graft_cfg)?)?;
        candle_core::safetensors::save(&graft_tensors, graft_dir.path().join("model.safetensors"))?;

        // 1. Server engine startup selects ModelFamily::Herb150mGe2Graft cleanly.
        let text_engine = HerbEngine::load(
            text_dir.path().to_str().unwrap(),
            Device::Cpu,
            DType::F32,
            Some(256),
            None,
            None,
            None,
            None,
            false,
        )?;
        let graft_engine = HerbEngine::load(
            graft_dir.path().to_str().unwrap(),
            Device::Cpu,
            DType::F32,
            Some(256),
            Some("herb-omni-graft"),
            Some("herb-omni-next"),
            None,
            None,
            false,
        )?;
        assert_eq!(text_engine.model_family, ModelFamily::UltrabertText);
        assert_eq!(graft_engine.model_family, ModelFamily::Herb150mGe2Graft);
        assert!(!graft_engine.is_eg2());
        assert!(graft_engine.modality_lora_loaded);
        assert!(graft_engine.capabilities.vision);
        assert!(graft_engine.capabilities.audio);
        assert!(graft_engine.capabilities.box_head);
        assert!(graft_engine.catalog.is_accepted("herb-omni-graft"));
        assert!(graft_engine.catalog.is_accepted("herb-omni-next"));
        assert!(graft_engine.catalog.is_accepted("herb-150m"));
        assert!(!graft_engine.catalog.is_accepted("herb-380m"));

        // 2. Pure-text (`has_media=false`) gives exact 0.000000 max abs diff vs raw UltraBERT herb-150m
        //    with zero calls to gemma4_vision / gemma4_audio.
        let state = Value::String("State".into());
        let st_ids = text_engine.tokenizer.encode_state(&state, true)?;
        let noul_q = Value::String("Healthy".into());
        let ct = Value::String("true".into());
        let cf = Value::String("false".into());
        let (_, mut noul_passes) = prepare_noul_passes(
            &text_engine.tokenizer,
            &st_ids,
            Some(&noul_q),
            Some(&ct),
            Some(&cf),
            256,
            OverflowPolicy::Truncate,
        )?;
        let p_noul = noul_passes.remove(0);

        let choice_q = Value::String("Question".into());
        let mut choice_criteria = IndexMap::new();
        choice_criteria.insert("yes".to_string(), None);
        choice_criteria.insert("no".to_string(), None);
        choice_criteria.insert("red".to_string(), None);
        let (_, mut choice_passes) = prepare_choice_passes(
            &text_engine.tokenizer,
            &st_ids,
            Some(&choice_q),
            &choice_criteria,
            1,
            256,
            OverflowPolicy::Truncate,
        )?;
        let p_choice = choice_passes.remove(0);

        let score_q = Value::String("Locate".into());
        let score_opts = vec![Value::String("low".into()), Value::String("high".into())];
        let (_, mut score_passes) = prepare_score_passes(
            &text_engine.tokenizer,
            &st_ids,
            Some(&score_q),
            &score_opts,
            256,
            OverflowPolicy::Truncate,
        )?;
        let p_score = score_passes.remove(0);
        let text_passes = vec![p_noul.clone(), p_choice, p_score];

        for cal in [false, true] {
            let ref_out = text_engine.score_batch(&text_passes, cal)?;
            let graft_out = graft_engine.score_batch(&text_passes, cal)?;
            for (qi, (r, g)) in ref_out.iter().zip(graft_out.iter()).enumerate() {
                assert_eq!(r.len(), g.len());
                for (oi, (&rv, &gv)) in r.iter().zip(g.iter()).enumerate() {
                    assert_eq!(
                        (rv - gv).abs(),
                        0.0,
                        "pure-text diff non-zero at cal={cal}, q={qi}, opt={oi}: {rv} vs {gv}"
                    );
                }
            }
        }
        let graft_media = graft_engine.graft_media.as_ref().expect("expected graft_media");
        assert_eq!(graft_media.vision_encode_count(), 0);
        assert_eq!(graft_media.audio_encode_count(), 0);

        // 3. Vision, Audio, Omni calibration & SpatialBoxHeadV3 grounding.
        let png = tiny_png_bytes(12, 24)?; // patch_size=4 -> hp=6, wp=3 -> k=3 -> hg=2, wg=1
        let pre_img = graft_engine.preprocess_raw_image(&png, 18)?;
        let (mel, t_mel, valid_frames) = graft_engine.preprocess_raw_audio(&vec![0.1f32; 8000])?;

        let ctx_vis = graft_engine
            .encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[])])?
            .remove(0)
            .expect("vision MediaContext");
        let ctx_aud = graft_engine
            .encode_preprocessed_media_batch(&[(&[], &[(mel.clone(), t_mel, valid_frames)])])?
            .remove(0)
            .expect("audio MediaContext");
        let ctx_omni = graft_engine
            .encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[(mel, t_mel, valid_frames)])])?
            .remove(0)
            .expect("omni MediaContext");

        assert_eq!(graft_media.vision_encode_count(), 2);
        assert_eq!(graft_media.audio_encode_count(), 2);

        for (ctx, expected_scale, label) in [
            (ctx_vis.clone(), 0.6_f32.exp(), "vision"),
            (ctx_aud.clone(), 0.9_f32.exp(), "audio"),
            (ctx_omni.clone(), 1.2_f32.exp(), "omni"),
        ] {
            let mut mp = p_noul.clone();
            mp.media = Some(ctx);
            let uncal = graft_engine.score_batch(std::slice::from_ref(&mp), false)?.remove(0);
            let cal = graft_engine.score_batch(&[mp], true)?.remove(0);
            assert!(uncal.iter().all(|v| v.is_finite()) && cal.iter().all(|v| v.is_finite()));
            let ratio = uncal[0] / cal[0];
            assert!(
                (ratio - expected_scale).abs() < 1e-4,
                "{label} calibrator scale mismatch: ratio={ratio}, expected={expected_scale}"
            );
        }

        // 4. Mixed-batch isolation: pure-text items co-batched with vision/audio/omni items
        //    must stay exact 0.000000 max abs diff vs standalone raw Herb-150M with zero extra
        //    vision/audio encoder invocations.
        let mut p_vis = p_noul.clone();
        p_vis.media = Some(ctx_vis.clone());
        let mut p_aud = p_noul.clone();
        p_aud.media = Some(ctx_aud);
        let mut p_omni = p_noul.clone();
        p_omni.media = Some(ctx_omni);
        let mixed_passes = vec![
            text_passes[0].clone(),
            p_vis.clone(),
            text_passes[1].clone(),
            p_aud.clone(),
            text_passes[2].clone(),
            p_omni.clone(),
        ];
        let enc_v_before = graft_media.vision_encode_count();
        let enc_a_before = graft_media.audio_encode_count();
        for cal in [false, true] {
            let ref_text = text_engine.score_batch(&text_passes, cal)?;
            let vis_solo = graft_engine.score_batch(std::slice::from_ref(&p_vis), cal)?.remove(0);
            let aud_solo = graft_engine.score_batch(std::slice::from_ref(&p_aud), cal)?.remove(0);
            let omni_solo = graft_engine.score_batch(std::slice::from_ref(&p_omni), cal)?.remove(0);
            let mixed_out = graft_engine.score_batch(&mixed_passes, cal)?;
            assert_eq!(mixed_out.len(), 6);

            for (text_slot, mixed_idx) in [(0usize, 0usize), (1, 2), (2, 4)] {
                assert_eq!(mixed_out[mixed_idx].len(), ref_text[text_slot].len());
                for (oi, (&rv, &mv)) in ref_text[text_slot].iter().zip(mixed_out[mixed_idx].iter()).enumerate() {
                    assert_eq!(
                        (rv - mv).abs(),
                        0.0,
                        "mixed-batch pure-text contamination at cal={cal}, slot={text_slot}, opt={oi}: {rv} vs {mv}"
                    );
                }
            }
            for (solo, mixed_idx, label) in [(&vis_solo, 1usize, "vis"), (&aud_solo, 3, "aud"), (&omni_solo, 5, "omni")] {
                for (oi, (&sv, &mv)) in solo.iter().zip(mixed_out[mixed_idx].iter()).enumerate() {
                    assert!(
                        (sv - mv).abs() < 1e-5,
                        "mixed-batch {label} drift at cal={cal}, opt={oi}: {sv} vs {mv}"
                    );
                }
            }
        }
        assert_eq!(graft_media.vision_encode_count(), enc_v_before);
        assert_eq!(graft_media.audio_encode_count(), enc_a_before);

        // SpatialBoxHeadV3 grounding with EarlyInline splicing (`<img_0>`)
        let box_preds = graft_engine.predict_box_batch_with_media_keys(
            &Value::String("Locate <img_0>".into()),
            &[Value::String("box <img_0>".into())],
            &[ctx_vis],
            Some(&[vec!["img_0".to_string()]]),
            false,
        )?;
        assert_eq!(box_preds.len(), 1);
        let bp = &box_preds[0];
        assert!(
            bp.top.is_finite()
                && bp.left.is_finite()
                && bp.bottom.is_finite()
                && bp.right.is_finite()
                && bp.confidence.is_finite(),
            "non-finite box prediction: {bp:?}"
        );
        assert!(bp.input_tokens > 4);
        Ok(())
    }
}
