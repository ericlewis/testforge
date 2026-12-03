//! Dev-only real-checkpoint numerical parity runner for `Eg2TextModel` (`HER-16` M2).
//!
//! Loads `backbone/config.json` and `backbone/model.safetensors`, runs a deterministic token batch
//! through `Eg2TextModel`, and saves F32 hidden states (`inputs_embeds`, `layer_0`, `layer_5`,
//! `layer_11`, `layer_23`, `embedding_hs`, `pooled_embedding`) to a `.safetensors` file for exact
//! layer-by-layer comparison against PyTorch `transformers` `EmbeddingGemma2Model`.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use herb_serve::config::Eg2BackboneConfig;
use herb_serve::model::eg2_text::Eg2TextModel;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct ParityInput {
    input_ids: Vec<Vec<u32>>,
    #[serde(default)]
    attention_mask: Option<Vec<Vec<u32>>>,
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let backbone_dir = PathBuf::from(
        parse_arg(&args, "--backbone-dir").context("Missing --backbone-dir <path>")?,
    );
    let input_json =
        PathBuf::from(parse_arg(&args, "--input-json").context("Missing --input-json <path>")?);
    let out_path = PathBuf::from(
        parse_arg(&args, "--out-safetensors").context("Missing --out-safetensors <path>")?,
    );
    let dtype = match parse_arg(&args, "--dtype").as_deref().unwrap_or("f32") {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("Unsupported --dtype {other}; expected f32 or bf16"),
    };

    let cfg_path = backbone_dir.join("config.json");
    let bb_cfg: Eg2BackboneConfig = serde_json::from_str(
        &std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?,
    )?;

    let weights_path = backbone_dir.join("model.safetensors");
    if !weights_path.is_file() {
        bail!("Missing backbone weights at {}", weights_path.display());
    }

    let raw_input: ParityInput = serde_json::from_str(
        &std::fs::read_to_string(&input_json)
            .with_context(|| format!("reading {}", input_json.display()))?,
    )?;
    let bsz = raw_input.input_ids.len();
    let seq_len = raw_input.input_ids.first().map(|r| r.len()).unwrap_or(0);
    if bsz == 0 || seq_len == 0 {
        bail!("input_ids must be non-empty 2D [B, L]");
    }
    let dev = Device::Cpu;
    let flat_ids: Vec<u32> = raw_input.input_ids.into_iter().flatten().collect();
    let input_ids = Tensor::from_vec(flat_ids, (bsz, seq_len), &dev)?;
    let attn_mask = if let Some(m) = raw_input.attention_mask {
        let flat_m: Vec<u32> = m.into_iter().flatten().collect();
        Some(Tensor::from_vec(flat_m, (bsz, seq_len), &dev)?)
    } else {
        None
    };

    let t0 = Instant::now();
    // SAFETY: memory-mapping local read-only safetensors checkpoint for single-process inference.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &dev)? };
    let model = Eg2TextModel::load(&bb_cfg.text_config, vb)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let inputs_embeds = model.embed_tokens_scaled(&input_ids)?;
    let taps = vec![0usize, 5, 11, 23];
    let out = model.forward_embeds_with_taps(&inputs_embeds, attn_mask.as_ref(), Some(&taps))?;
    let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut dump: HashMap<String, Tensor> = HashMap::new();
    dump.insert("inputs_embeds".into(), inputs_embeds.to_dtype(DType::F32)?);
    for (idx, t) in out.tapped_layers {
        dump.insert(format!("layer_{idx}"), t.to_dtype(DType::F32)?);
    }
    dump.insert(
        "embedding_hs".into(),
        out.embedding_hs.to_dtype(DType::F32)?,
    );
    dump.insert(
        "pooled_embedding".into(),
        out.pooled_embedding.to_dtype(DType::F32)?,
    );
    candle_core::safetensors::save(&dump, &out_path)
        .with_context(|| format!("writing {}", out_path.display()))?;

    println!(
        "eg2_text_parity ok: dtype={dtype:?} b={bsz} l={seq_len} load_ms={load_ms:.1} infer_ms={infer_ms:.1} out={}",
        out_path.display()
    );
    Ok(())
}
