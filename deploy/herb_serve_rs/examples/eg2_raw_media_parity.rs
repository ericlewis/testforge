use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use herb_serve::config::Eg2BundleFiles;
use herb_serve::media::{decode_audio_bytes_to_16k_mono, eg2_log_mel_single, PreprocessedImage};
use herb_serve::model::eg2_omni::{resolve_noul_p_true, Eg2OmniRuntime};
use herb_serve::model::eg2_vision::preprocess_eg2_image_bytes;
use herb_serve::model::omni_v3::compute_spatial_box_grid;
use herb_serve::render::{
    parsed_state, render_value, softmax_f32, Eg2PromptRenderer, Eg2RenderedPrompt, MediaContext,
    OverflowPolicy, PreparedQuestionMeta, SequencePass,
};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            if i + 1 < args.len() {
                return Some(args[i + 1].clone());
            }
        } else if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn resolve_safetensors_in_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    let index_path = dir.join("model.safetensors.index.json");
    if single.is_file() {
        Ok(vec![single])
    } else if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path)
            .with_context(|| format!("reading {}", index_path.display()))?;
        let val: Value = serde_json::from_str(&raw).context("parsing model.safetensors.index.json")?;
        let wm = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("missing weight_map in model.safetensors.index.json")?;
        let mut names: Vec<String> = wm
            .values()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect();
        names.sort();
        names.dedup();
        if names.is_empty() {
            bail!("empty weight_map in {}", index_path.display());
        }
        Ok(names.into_iter().map(|s| dir.join(s)).collect())
    } else {
        bail!(
            "Could not find model.safetensors or model.safetensors.index.json in {}",
            dir.display()
        );
    }
}

fn find_token_spans(ids: &[u32], boi_id: u32, eoi_id: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] == boi_id {
            let start = i + 1;
            let mut end = start;
            while end < ids.len() && ids[end] != eoi_id {
                end += 1;
            }
            if end < ids.len() {
                spans.push((start, end));
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    spans
}

#[derive(Debug, Serialize)]
struct ImageStageA {
    hp: usize,
    wp: usize,
    hg: usize,
    wg: usize,
    vision_tokens: usize,
    num_patches: usize,
    orig_w: usize,
    orig_h: usize,
}

#[derive(Debug, Serialize)]
struct AudioStageA {
    num_samples_16k: usize,
    t_mel: usize,
    n_mels: usize,
    valid_frames: usize,
    audio_tokens: usize,
}

#[derive(Debug, Serialize)]
struct PromptStageA {
    kind: String,
    opt_keys: Vec<String>,
    perm_key_lists: Vec<Vec<String>>,
    input_ids: Vec<u32>,
    q_span: [usize; 2],
    o_spans: Vec<[usize; 2]>,
    image_content_spans: Vec<[usize; 2]>,
    audio_content_spans: Vec<[usize; 2]>,
    unpadded_len: usize,
    truncated: bool,
    dropped_state_tokens: usize,
}

#[derive(Debug, Serialize)]
struct StageASummary {
    image: Option<ImageStageA>,
    audio: Option<AudioStageA>,
    prompts: Map<String, Value>,
}

#[derive(Debug, Serialize)]
struct DecisionStageB {
    kind: String,
    opt_keys: Vec<String>,
    raw_logits: Vec<f32>,
    cal_logits: Vec<f32>,
    raw_probs: Vec<f64>,
    cal_probs: Vec<f64>,
    predicted_key: Option<String>,
    p_true_raw: Option<f64>,
    p_true_cal: Option<f64>,
}

#[derive(Debug, Serialize)]
struct BoxStageB {
    box_tlbr: [f64; 4],
    confidence: f64,
    conf_logit: f64,
    input_tokens: usize,
}

#[derive(Debug, Serialize)]
struct StageBSummary {
    decisions: Map<String, Value>,
    box_pred: Option<BoxStageB>,
    vision_encode_count: usize,
    audio_encode_count: usize,
}

#[derive(Debug, Serialize)]
struct ConfigSummary {
    cal_a: [f32; 3],
    cal_b: [f32; 3],
    vision_cal_a: Option<[f32; 3]>,
    vision_cal_b: Option<[f32; 3]>,
    audio_cal_a: Option<[f32; 3]>,
    audio_cal_b: Option<[f32; 3]>,
    omni_cal_a: Option<[f32; 3]>,
    omni_cal_b: Option<[f32; 3]>,
    effective_cal_a: [f32; 3],
    effective_cal_b: [f32; 3],
    pooling_kernel_size: usize,
    vision_default_output_length: usize,
    selected_indices: Vec<usize>,
}

#[derive(Debug, Serialize)]
struct RawMediaParityReport {
    mode: String,
    task: String,
    dtype: String,
    device: String,
    load_ms: f64,
    preprocess_ms: f64,
    encode_ms: f64,
    infer_ms: f64,
    config_summary: ConfigSummary,
    stage_a: StageASummary,
    stage_b: Option<StageBSummary>,
}

fn build_prompt_stage_a(
    kind: &str,
    meta: &PreparedQuestionMeta,
    pass: &SequencePass,
    runtime: &Eg2OmniRuntime,
) -> PromptStageA {
    let (opt_keys, perm_key_lists) = match meta {
        PreparedQuestionMeta::Eg2Noul { option_keys, .. } => {
            (option_keys.clone(), vec![option_keys.clone()])
        }
        PreparedQuestionMeta::Choice {
            orig_keys,
            perm_key_lists,
            ..
        } => (orig_keys.clone(), perm_key_lists.clone()),
        PreparedQuestionMeta::Score { keys, .. } => (keys.clone(), vec![keys.clone()]),
        PreparedQuestionMeta::Noul { .. } => (
            vec!["true".to_string(), "false".to_string()],
            vec![vec!["true".to_string(), "false".to_string()]],
        ),
    };
    let img_spans = find_token_spans(&pass.input_ids, runtime.boi_token_id, runtime.eoi_token_id);
    let aud_spans = find_token_spans(&pass.input_ids, runtime.boa_token_id, runtime.eoa_token_id);
    PromptStageA {
        kind: kind.to_string(),
        opt_keys,
        perm_key_lists,
        input_ids: pass.input_ids.clone(),
        q_span: [pass.q_span.0, pass.q_span.1],
        o_spans: pass.o_spans.iter().map(|&(s, e)| [s, e]).collect(),
        image_content_spans: img_spans.into_iter().map(|(s, e)| [s, e]).collect(),
        audio_content_spans: aud_spans.into_iter().map(|(s, e)| [s, e]).collect(),
        unpadded_len: pass.unpadded_len,
        truncated: pass.truncated,
        dropped_state_tokens: pass.dropped_state_tokens,
    }
}

fn build_box_prompt_stage_a(
    runtime: &Eg2OmniRuntime,
    state: &Value,
    box_question: &Value,
    vision_tokens: usize,
) -> Result<PromptStageA> {
    let parsed = parsed_state(state, false);
    let state_str = if parsed.is_null() {
        String::new()
    } else {
        render_value(&parsed).trim().to_string()
    };
    let inst_raw = render_value(box_question);
    let inst_clean = if inst_raw.trim().is_empty() {
        "Locate target.".to_string()
    } else {
        inst_raw.trim().to_string()
    };
    let mut parts = vec![format!("Target scene: {}", runtime.renderer.image_token)];
    if !state_str.is_empty() {
        parts.push(state_str);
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
    let expanded = runtime.renderer.expand_with_media(
        &base_prompt,
        &[vision_tokens],
        &[],
        &runtime.boi_token,
        &runtime.eoi_token,
        &runtime.boa_token,
        &runtime.eoa_token,
    );
    let enc = runtime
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
    let img_spans = find_token_spans(&ids, runtime.boi_token_id, runtime.eoi_token_id);
    let aud_spans = find_token_spans(&ids, runtime.boa_token_id, runtime.eoa_token_id);
    Ok(PromptStageA {
        kind: "box".to_string(),
        opt_keys: Vec::new(),
        perm_key_lists: Vec::new(),
        unpadded_len: ids.len(),
        input_ids: ids,
        q_span: [q_span.0, q_span.1],
        o_spans: Vec::new(),
        image_content_spans: img_spans.into_iter().map(|(s, e)| [s, e]).collect(),
        audio_content_spans: aud_spans.into_iter().map(|(s, e)| [s, e]).collect(),
        truncated: false,
        dropped_state_tokens: 0,
    })
}

fn score_decision_passes(
    runtime: &Eg2OmniRuntime,
    kind: &str,
    meta: &PreparedQuestionMeta,
    passes: &[SequencePass],
) -> Result<DecisionStageB> {
    let raw_all = runtime.score_batch(passes, false)?;
    let cal_all = runtime.score_batch(passes, true)?;
    let raw_logits = raw_all.first().context("missing raw logits")?.clone();
    let cal_logits = cal_all.first().context("missing calibrated logits")?.clone();
    let raw_probs = softmax_f32(&raw_logits);
    let cal_probs = softmax_f32(&cal_logits);
    let opt_keys = match meta {
        PreparedQuestionMeta::Eg2Noul { option_keys, .. } => option_keys.clone(),
        PreparedQuestionMeta::Choice { perm_key_lists, orig_keys, .. } => perm_key_lists
            .first()
            .cloned()
            .unwrap_or_else(|| orig_keys.clone()),
        PreparedQuestionMeta::Score { keys, .. } => keys.clone(),
        PreparedQuestionMeta::Noul { .. } => vec!["true".to_string(), "false".to_string()],
    };
    let predicted_key = opt_keys
        .iter()
        .zip(cal_probs.iter())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(k, _)| k.clone());
    let (p_true_raw, p_true_cal) = if kind == "noul" {
        (
            resolve_noul_p_true(&opt_keys, &raw_probs),
            resolve_noul_p_true(&opt_keys, &cal_probs),
        )
    } else {
        (None, None)
    };
    Ok(DecisionStageB {
        kind: kind.to_string(),
        opt_keys,
        raw_logits,
        cal_logits,
        raw_probs,
        cal_probs,
        predicted_key,
        p_true_raw,
        p_true_cal,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(parse_arg(&args, "--model-dir").context("Missing --model-dir")?);
    let config_override = parse_arg(&args, "--config-override").map(PathBuf::from);
    let tok_path = match parse_arg(&args, "--tokenizer-path") {
        Some(p) => PathBuf::from(p),
        None => {
            let root = model_dir.join("tokenizer.json");
            let bb = model_dir.join("backbone").join("tokenizer.json");
            if root.is_file() {
                root
            } else if bb.is_file() {
                bb
            } else {
                bail!(
                    "Missing --tokenizer-path and neither {} nor {} exists",
                    root.display(),
                    bb.display()
                );
            }
        }
    };

    let image_path = parse_arg(&args, "--image-path").map(PathBuf::from);
    let audio_path = parse_arg(&args, "--audio-path").map(PathBuf::from);
    let mode = parse_arg(&args, "--mode").unwrap_or_else(|| {
        match (image_path.is_some(), audio_path.is_some()) {
            (true, true) => "image_and_audio".to_string(),
            (true, false) => "image_only".to_string(),
            (false, true) => "audio_only".to_string(),
            (false, false) => "text_only".to_string(),
        }
    });
    match mode.as_str() {
        "image_only" => {
            if image_path.is_none() || audio_path.is_some() {
                bail!("--mode image_only requires --image-path and forbids --audio-path");
            }
        }
        "audio_only" => {
            if audio_path.is_none() || image_path.is_some() {
                bail!("--mode audio_only requires --audio-path and forbids --image-path");
            }
        }
        "image_and_audio" => {
            if image_path.is_none() || audio_path.is_none() {
                bail!("--mode image_and_audio requires both --image-path and --audio-path");
            }
        }
        "text_only" => {
            if image_path.is_some() || audio_path.is_some() {
                bail!("--mode text_only forbids --image-path and --audio-path");
            }
        }
        other => bail!("Unsupported --mode {other:?}"),
    }

    let task = parse_arg(&args, "--task").unwrap_or_else(|| {
        if image_path.is_some() {
            "both".to_string()
        } else {
            "decisions".to_string()
        }
    });
    if (task == "box" || task == "both") && image_path.is_none() {
        bail!("--task {task} requires --image-path");
    }

    let kind = parse_arg(&args, "--kind").unwrap_or_else(|| "choice".to_string());
    let orders: usize = parse_arg(&args, "--orders")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let seq_limit: usize = parse_arg(&args, "--seq-limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    let dtype_str = parse_arg(&args, "--dtype").unwrap_or_else(|| "f32".to_string());
    let dtype = match dtype_str.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("Unsupported --dtype {other}"),
    };
    let dev_str = parse_arg(&args, "--device").unwrap_or_else(|| "cpu".to_string());
    let dev = match dev_str.as_str() {
        "cpu" => Device::Cpu,
        "cuda" => Device::new_cuda(0).context("initializing CUDA device 0")?,
        other => bail!("Unsupported --device {other}"),
    };
    let skip_forward = has_flag(&args, "--skip-forward");

    let state_val = match parse_arg(&args, "--state-json") {
        Some(raw) => serde_json::from_str::<Value>(&raw).context("parsing --state-json")?,
        None => match parse_arg(&args, "--state") {
            Some(s) => Value::String(s),
            None => Value::Null,
        },
    };
    let question_str = parse_arg(&args, "--question")
        .unwrap_or_else(|| "What is the sum of the least and highest value in the graph?".to_string());
    let options_json_str = parse_arg(&args, "--options-json")
        .unwrap_or_else(|| r#"{"A":"0.81","B":"1.11","C":"0.91","D":"1.51"}"#.to_string());
    let options_val: Map<String, Value> =
        serde_json::from_str(&options_json_str).context("parsing --options-json")?;
    let mut criteria_map: IndexMap<String, Option<Value>> = IndexMap::new();
    for (k, v) in options_val {
        criteria_map.insert(k, Some(v));
    }
    let noul_question_str =
        parse_arg(&args, "--noul-question").unwrap_or_else(|| question_str.clone());
    let noul_true_val = parse_arg(&args, "--noul-true").map(Value::String);
    let noul_false_val = parse_arg(&args, "--noul-false").map(Value::String);
    let box_question_str =
        parse_arg(&args, "--box-question").unwrap_or_else(|| "Locate the chart area.".to_string());

    let out_json = PathBuf::from(parse_arg(&args, "--out-json").context("Missing --out-json")?);
    let out_st = PathBuf::from(
        parse_arg(&args, "--out-safetensors").context("Missing --out-safetensors")?,
    );

    let backbone_dir = model_dir.join("backbone");
    let bundle = Eg2BundleFiles {
        herb_eg2_config_path: config_override.unwrap_or_else(|| model_dir.join("herb_eg2_config.json")),
        heads_safetensors: model_dir.join("herb_eg2_heads.safetensors"),
        backbone_config_path: backbone_dir.join("config.json"),
        backbone_safetensors: resolve_safetensors_in_dir(&backbone_dir)?,
        backbone_dir,
    };

    let t_load = Instant::now();
    let runtime = Eg2OmniRuntime::load_from_bundle(&bundle, &tok_path, dtype, &dev)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_pre = Instant::now();
    let mut dump_tensors: HashMap<String, Tensor> = HashMap::new();
    let mut pre_imgs: Vec<PreprocessedImage> = Vec::new();
    let mut image_stage_a: Option<ImageStageA> = None;
    let k = runtime
        .backbone_config
        .vision_config
        .pooling_kernel_size
        .max(1);

    if let Some(ref img_p) = image_path {
        let bytes = std::fs::read(img_p).with_context(|| format!("reading {}", img_p.display()))?;
        let raw_img = image::load_from_memory(&bytes)
            .with_context(|| format!("decoding image dims from {}", img_p.display()))?;
        let orig_w = raw_img.width() as usize;
        let orig_h = raw_img.height() as usize;
        let (pv, pos_ids, grid) = preprocess_eg2_image_bytes(
            &bytes,
            &runtime.backbone_config.vision_config,
            &Device::Cpu,
        )?;
        let patches_2d = pv.squeeze(0)?.to_dtype(DType::F32)?;
        let pos_2d = pos_ids.squeeze(0)?;
        let patches_vec = patches_2d.flatten_all()?.to_vec1::<f32>()?;
        let n_patches = grid.hp * grid.wp;
        dump_tensors.insert("image_patches".to_string(), patches_2d);
        dump_tensors.insert("image_position_ids".to_string(), pos_2d);
        dump_tensors.insert(
            "image_meta".to_string(),
            Tensor::from_vec(
                vec![grid.hp as i64, grid.wp as i64, orig_w as i64, orig_h as i64],
                (4,),
                &Device::Cpu,
            )?,
        );
        let box_grid = compute_spatial_box_grid(grid.hp, grid.wp, k)?;
        image_stage_a = Some(ImageStageA {
            hp: grid.hp,
            wp: grid.wp,
            hg: box_grid.hg,
            wg: box_grid.wg,
            vision_tokens: box_grid.hg * box_grid.wg,
            num_patches: n_patches,
            orig_w,
            orig_h,
        });
        pre_imgs.push(PreprocessedImage {
            patches: patches_vec,
            hp: grid.hp,
            wp: grid.wp,
            orig_w,
            orig_h,
        });
    }

    let mut pre_auds: Vec<(Vec<f32>, usize, usize)> = Vec::new();
    let mut audio_stage_a: Option<AudioStageA> = None;
    if let Some(ref aud_p) = audio_path {
        let bytes = std::fs::read(aud_p).with_context(|| format!("reading {}", aud_p.display()))?;
        let dec = decode_audio_bytes_to_16k_mono(&bytes, 16000)?;
        let n_samples = dec.samples_16k.len();
        let (mel, t_mel, valid_frames) = eg2_log_mel_single(&dec.samples_16k)?;
        let audio_tokens = valid_frames / 4;
        dump_tensors.insert(
            "audio_samples_16k".to_string(),
            Tensor::from_vec(dec.samples_16k.clone(), (n_samples,), &Device::Cpu)?,
        );
        dump_tensors.insert(
            "audio_mel_features".to_string(),
            Tensor::from_vec(mel.clone(), (t_mel, 128), &Device::Cpu)?,
        );
        dump_tensors.insert(
            "audio_valid_frames".to_string(),
            Tensor::from_vec(vec![valid_frames as i64], (1,), &Device::Cpu)?,
        );
        audio_stage_a = Some(AudioStageA {
            num_samples_16k: n_samples,
            t_mel,
            n_mels: 128,
            valid_frames,
            audio_tokens,
        });
        pre_auds.push((mel, t_mel, valid_frames));
    }
    let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let t_enc = Instant::now();
    let media_ctx = if skip_forward || (pre_imgs.is_empty() && pre_auds.is_empty()) {
        None
    } else {
        let encoded = runtime.encode_media_batch(&[(&pre_imgs, &pre_auds)])?;
        encoded.into_iter().next().flatten()
    };
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    // Even under --skip-forward we still can build PromptStageA ONLY if media_ctx exists;
    // when media_ctx is present, run prompt construction on the actual runtime passes.
    let mut prompt_map = Map::new();
    let mut decision_map = Map::new();
    let mut box_pred_out: Option<BoxStageB> = None;

    let t_inf = Instant::now();
    if let Some(ref mctx) = media_ctx {
        if let Some(ref img_embed) = mctx.eg2_image_embeds.first() {
            dump_tensors.insert(
                "vision_embeds".to_string(),
                img_embed.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            );
        }
        if let Some((ref vis_grid, _, _)) = mctx.vis_grids.as_ref().and_then(|v| v.first()) {
            dump_tensors.insert(
                "vision_pre_pool".to_string(),
                vis_grid.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            );
        }
        if let Some(ref aud_embed) = mctx.eg2_audio_embeds.first() {
            dump_tensors.insert(
                "audio_embeds".to_string(),
                aud_embed.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            );
        }
    }

    let prompt_media_ctx: Option<Arc<MediaContext>> = if media_ctx.is_some() {
        media_ctx.clone()
    } else if image_stage_a.is_some() || audio_stage_a.is_some() {
        let mut eg2_image_embeds = Vec::new();
        if let Some(ref im) = image_stage_a {
            eg2_image_embeds.push(Tensor::zeros((im.vision_tokens, 1), DType::F32, &Device::Cpu)?);
        }
        let mut eg2_audio_embeds = Vec::new();
        if let Some(ref au) = audio_stage_a {
            eg2_audio_embeds.push(Tensor::zeros((au.audio_tokens, 1), DType::F32, &Device::Cpu)?);
        }
        Some(Arc::new(MediaContext {
            prefix: None,
            prefix_len: 0,
            vis_grids: None,
            vis_proj_shapes: None,
            vis_pooled: None,
            box_static_feats: Arc::new(std::sync::OnceLock::new()),
            aud_seq: None,
            eg2_image_embeds,
            eg2_audio_embeds,
            use_vision: image_stage_a.is_some(),
            use_audio: audio_stage_a.is_some(),
        }))
    } else {
        None
    };

    let run_decisions = task == "decisions" || task == "both";
    let run_box = task == "box" || task == "both";

    if run_decisions {
        let q_val = Value::String(question_str.clone());
        let run_choice = kind == "choice" || kind == "both" || kind == "all";
        let run_noul = kind == "noul" || kind == "both" || kind == "all";

        if run_choice {
            let (meta, passes) = runtime.prepare_choice_passes(
                &state_val,
                Some(&q_val),
                &criteria_map,
                orders,
                seq_limit,
                OverflowPolicy::Error,
                prompt_media_ctx.clone(),
            )?;
            let p0 = passes.first().context("empty choice passes")?;
            prompt_map.insert(
                "choice".to_string(),
                serde_json::to_value(build_prompt_stage_a("choice", &meta, p0, &runtime))?,
            );
            if !skip_forward {
                let dec = score_decision_passes(&runtime, "choice", &meta, &passes)?;
                decision_map.insert("choice".to_string(), serde_json::to_value(dec)?);
            }
        }

        if run_noul {
            let nq_val = Value::String(noul_question_str.clone());
            let (meta, passes) = runtime.prepare_noul_passes(
                &state_val,
                Some(&nq_val),
                noul_true_val.as_ref(),
                noul_false_val.as_ref(),
                seq_limit,
                OverflowPolicy::Error,
                prompt_media_ctx.clone(),
            )?;
            let p0 = passes.first().context("empty noul passes")?;
            prompt_map.insert(
                "noul".to_string(),
                serde_json::to_value(build_prompt_stage_a("noul", &meta, p0, &runtime))?,
            );
            if !skip_forward {
                let dec = score_decision_passes(&runtime, "noul", &meta, &passes)?;
                decision_map.insert("noul".to_string(), serde_json::to_value(dec)?);
            }
        }
    }

    if run_box {
        let vis_tokens = image_stage_a
            .as_ref()
            .map(|im| im.vision_tokens)
            .context("missing ImageStageA")?;
        let box_q_val = Value::String(box_question_str.clone());
        prompt_map.insert(
            "box".to_string(),
            serde_json::to_value(build_box_prompt_stage_a(
                &runtime,
                &state_val,
                &box_q_val,
                vis_tokens,
            )?)?,
        );
        if !skip_forward {
            let mctx = media_ctx.clone().context("missing MediaContext for box task")?;
            let preds = runtime.predict_box_batch(&state_val, &[box_q_val], &[mctx], false)?;
            let pred = preds.first().context("empty box predictions")?;
            let p_clamped = pred.confidence.clamp(1e-7, 1.0 - 1e-7);
            let conf_logit = (p_clamped / (1.0 - p_clamped)).ln();
            box_pred_out = Some(BoxStageB {
                box_tlbr: [pred.top, pred.left, pred.bottom, pred.right],
                confidence: pred.confidence,
                conf_logit,
                input_tokens: pred.input_tokens,
            });
        }
    }
    let infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

    if let Some(parent) = out_st.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    candle_core::safetensors::save(&dump_tensors, &out_st)
        .with_context(|| format!("writing {}", out_st.display()))?;

    let (eff_cal_a, eff_cal_b) =
        runtime.resolve_modality_calibrator(image_path.is_some(), audio_path.is_some());

    let report = RawMediaParityReport {
        mode,
        task,
        dtype: dtype_str,
        device: dev_str,
        load_ms,
        preprocess_ms,
        encode_ms,
        infer_ms,
        config_summary: ConfigSummary {
            cal_a: runtime.cal_a,
            cal_b: runtime.cal_b,
            vision_cal_a: runtime.vision_cal_a,
            vision_cal_b: runtime.vision_cal_b,
            audio_cal_a: runtime.audio_cal_a,
            audio_cal_b: runtime.audio_cal_b,
            omni_cal_a: runtime.omni_cal_a,
            omni_cal_b: runtime.omni_cal_b,
            effective_cal_a: eff_cal_a,
            effective_cal_b: eff_cal_b,
            pooling_kernel_size: k,
            vision_default_output_length: runtime.backbone_config.vision_config.default_output_length,
            selected_indices: runtime.selected_indices.clone(),
        },
        stage_a: StageASummary {
            image: image_stage_a,
            audio: audio_stage_a,
            prompts: prompt_map,
        },
        stage_b: if skip_forward {
            None
        } else {
            Some(StageBSummary {
                decisions: decision_map,
                box_pred: box_pred_out,
                vision_encode_count: runtime.vision_encode_count(),
                audio_encode_count: runtime.audio_encode_count(),
            })
        },
    };

    if let Some(parent) = out_json.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)
        .with_context(|| format!("writing {}", out_json.display()))?;

    println!(
        "eg2_raw_media_parity ok: mode={} task={} dtype={} load_ms={:.1} pre_ms={:.1} enc_ms={:.1} inf_ms={:.1}",
        report.mode,
        report.task,
        report.dtype,
        report.load_ms,
        report.preprocess_ms,
        report.encode_ms,
        report.infer_ms
    );
    Ok(())
}
