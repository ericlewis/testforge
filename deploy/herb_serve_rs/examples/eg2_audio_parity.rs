//! Dev-only real-checkpoint `gemma4_audio` + `embed_audio` parity runner (`HER-16` M4b).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use herb_serve::config::Eg2BackboneConfig;
use herb_serve::model::eg2_audio::Eg2AudioModel;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Serialize)]
struct AudioParityJson {
    dtype: String,
    load_ms: f64,
    infer_ms: f64,
    t_mel: usize,
    t_sub: usize,
    valid_tokens: usize,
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
    let features_st = PathBuf::from(
        parse_arg(&args, "--features-safetensors").context("Missing --features-safetensors")?,
    );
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
    let bb_cfg: Eg2BackboneConfig = serde_json::from_str(
        &std::fs::read_to_string(ckpt_dir.join("backbone").join("config.json"))
            .context("reading backbone/config.json")?,
    )?;

    let t0 = Instant::now();
    let model = Eg2AudioModel::load_from_safetensors(
        &bb_cfg.audio_config,
        bb_cfg.text_config.hidden_size,
        &[ckpt_dir.join("backbone").join("model.safetensors")],
        dtype,
        &dev,
    )?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let inputs = candle_core::safetensors::load(&features_st, &dev)
        .with_context(|| format!("loading {}", features_st.display()))?;
    let input_features = inputs
        .get("input_features")
        .context("missing input_features")?;
    let t_mel = input_features.dim(1)?;
    let mask_vec: Option<Vec<Vec<bool>>> = if let Some(m) = inputs.get("input_features_mask") {
        let m_rows = m.to_dtype(DType::I64)?.to_vec2::<i64>()?;
        Some(
            m_rows
                .into_iter()
                .map(|r| r.into_iter().map(|v| v != 0).collect())
                .collect(),
        )
    } else {
        None
    };

    let t1 = Instant::now();
    let out = model.forward_features(input_features, mask_vec.as_deref())?;
    let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t_sub = out.audio_tokens.dim(1)?;
    let valid_tokens = out.valid_audio_embeds[0].dim(0)?;

    let mut dump = HashMap::new();
    dump.insert(
        "audio_tokens".to_string(),
        out.audio_tokens.get(0)?.to_dtype(DType::F32)?,
    );
    dump.insert(
        "projected_audio_embeds".to_string(),
        out.projected_audio_embeds.get(0)?.to_dtype(DType::F32)?,
    );
    dump.insert(
        "valid_audio_embeds".to_string(),
        out.valid_audio_embeds[0].to_dtype(DType::F32)?,
    );
    candle_core::safetensors::save(&dump, &out_st)?;

    let summary = AudioParityJson {
        dtype: dtype_str,
        load_ms,
        infer_ms,
        t_mel,
        t_sub,
        valid_tokens,
        tensors_path: out_st.display().to_string(),
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&summary)?)?;
    println!(
        "eg2_audio_parity ok: dtype={dtype:?} t_mel={t_mel}->t_sub={t_sub} valid={valid_tokens} load_ms={load_ms:.1} infer_ms={infer_ms:.1}"
    );
    Ok(())
}
