//! Dev-only real-checkpoint `gemma4_vision` + `SpatialBoxHeadV3` (`k=3`) parity runner (`HER-16` M4a).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use herb_serve::model::eg2_vision::Eg2VisionBoxPipeline;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Serialize)]
struct BoxParityJson {
    dtype: String,
    load_ms: f64,
    infer_ms: f64,
    grid: [usize; 5], // [hp, wp, hg, wg, k]
    image_span: (usize, usize),
    question_span: (usize, usize),
    box_tlbr: [f64; 4],
    box_xyxy: [f64; 4],
    confidence: f64,
    conf_logit: f64,
    tensors_path: String,
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ckpt_dir = PathBuf::from(
        parse_arg(&args, "--checkpoint-dir").context("Missing --checkpoint-dir")?,
    );
    let tok_path = PathBuf::from(
        parse_arg(&args, "--tokenizer-path").context("Missing --tokenizer-path")?,
    );
    let patches_st = PathBuf::from(
        parse_arg(&args, "--patches-safetensors").context("Missing --patches-safetensors")?,
    );
    let instructions = parse_arg(&args, "--instructions")
        .unwrap_or_else(|| "Locate the red target square.".to_string());
    let out_json = PathBuf::from(parse_arg(&args, "--out-json").context("Missing --out-json")?);
    let out_st = PathBuf::from(
        parse_arg(&args, "--out-safetensors").context("Missing --out-safetensors")?,
    );
    let dtype_str = parse_arg(&args, "--dtype").unwrap_or_else(|| "f32".to_string());
    let dtype = match dtype_str.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("Unsupported --dtype {other}"),
    };

    let dev = Device::Cpu;
    let t0 = Instant::now();
    let pipe = Eg2VisionBoxPipeline::load_from_paths(
        &ckpt_dir.join("herb_eg2_config.json"),
        &ckpt_dir.join("herb_eg2_heads.safetensors"),
        &ckpt_dir.join("backbone").join("config.json"),
        &[ckpt_dir.join("backbone").join("model.safetensors")],
        &tok_path,
        dtype,
        &dev,
    )?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let loaded_inputs = candle_core::safetensors::load(&patches_st, &dev)
        .with_context(|| format!("loading {}", patches_st.display()))?;
    let pixel_values = loaded_inputs
        .get("pixel_values")
        .context("missing pixel_values")?;
    let image_position_ids = loaded_inputs
        .get("image_position_ids")
        .context("missing image_position_ids")?;

    let t1 = Instant::now();
    let res = pipe.predict_box_from_patches(
        pixel_values,
        image_position_ids,
        &instructions,
        None,
    )?;
    let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut dump = HashMap::new();
    dump.insert(
        "vision_tokens".to_string(),
        res.vision.pre_pool_patches[0].to_dtype(DType::F32)?,
    );
    dump.insert(
        "pooler_output".to_string(),
        res.vision.pooler_outputs[0].to_dtype(DType::F32)?,
    );
    dump.insert(
        "projected_vision_embeds".to_string(),
        res.vision.projected_vision_embeds[0].to_dtype(DType::F32)?,
    );
    dump.insert(
        "mask_logits".to_string(),
        res.box_pred.mask_logits.to_dtype(DType::F32)?,
    );
    candle_core::safetensors::save(&dump, &out_st)?;

    let g = res.vision.grids[0];
    let report = BoxParityJson {
        dtype: dtype_str,
        load_ms,
        infer_ms,
        grid: [g.hp, g.wp, g.hg, g.wg, g.pooling_kernel_size],
        image_span: res.image_span,
        question_span: res.question_span,
        box_tlbr: res.box_pred.box_tlbr(),
        box_xyxy: res.box_pred.box_xyxy(),
        confidence: res.box_pred.confidence,
        conf_logit: res.box_pred.conf_logit(),
        tensors_path: out_st.display().to_string(),
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
    println!(
        "eg2_vision_box_parity ok: dtype={:?} grid=({},{})->({},{}) load_ms={:.1} infer_ms={:.1}",
        dtype, g.hp, g.wp, g.hg, g.wg, load_ms, infer_ms
    );
    Ok(())
}
