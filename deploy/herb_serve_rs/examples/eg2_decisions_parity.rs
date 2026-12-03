//! Dev-only real-checkpoint E2E decision parity runner (`HER-16` M3).
//!
//! Loads a real `HerbEmbeddingGemma2` checkpoint (`herb_eg2_config.json`, `herb_eg2_heads.safetensors`,
//! `backbone/config.json`, `backbone/model.safetensors`, `tokenizer.json`), scores a batch of typed
//! `noul`, `choice`, and `score` prompts, and writes JSON logits, probabilities, R1 `p_true`, spans,
//! and timing metrics for parity comparison against Python `HerbEmbeddingGemma2`.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use herb_serve::model::eg2_omni::{Eg2DecisionInput, Eg2DecisionPipeline};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct ParityCase {
    id: String,
    #[serde(default)]
    state: Option<Value>,
    question: String,
    options: IndexMap<String, Value>,
    kind: String,
}

#[derive(Debug, Deserialize)]
struct ParitySuite {
    cases: Vec<ParityCase>,
}

#[derive(Debug, Serialize)]
struct CaseResult {
    id: String,
    kind: String,
    q_type_id: usize,
    opt_keys: Vec<String>,
    q_span: (usize, usize),
    o_spans: Vec<(usize, usize)>,
    logits: Vec<f32>,
    probs: Vec<f64>,
    p_true: Option<f64>,
    pooled_emb_head4: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct ParityReport {
    dtype: String,
    load_ms: f64,
    infer_ms: f64,
    selected_indices: Vec<usize>,
    results: Vec<CaseResult>,
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint_dir = parse_arg(&args, "--checkpoint-dir")
        .context("Missing --checkpoint-dir <path>")?;
    let tok_override = parse_arg(&args, "--tokenizer-path").map(PathBuf::from);
    let input_json = PathBuf::from(
        parse_arg(&args, "--input-json").context("Missing --input-json <path>")?,
    );
    let out_json = PathBuf::from(
        parse_arg(&args, "--out-json").context("Missing --out-json <path>")?,
    );
    let dtype_str = parse_arg(&args, "--dtype").unwrap_or_else(|| "f32".to_string());
    let dtype = match dtype_str.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("Unsupported --dtype {other}; expected f32 or bf16"),
    };

    let suite: ParitySuite = serde_json::from_str(
        &std::fs::read_to_string(&input_json)
            .with_context(|| format!("reading {}", input_json.display()))?,
    )?;

    let t0 = Instant::now();
    let pipeline = Eg2DecisionPipeline::load(
        &checkpoint_dir,
        tok_override.as_deref(),
        dtype,
        &Device::Cpu,
    )?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let inputs: Vec<Eg2DecisionInput<'_>> = suite
        .cases
        .iter()
        .map(|c| Eg2DecisionInput {
            state: c.state.as_ref(),
            question: &c.question,
            options: &c.options,
            kind: &c.kind,
        })
        .collect();

    let t1 = Instant::now();
    let outputs = pipeline.predict_decisions(&inputs, true)?;
    let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut results = Vec::with_capacity(outputs.len());
    for (case, out) in suite.cases.iter().zip(outputs.into_iter()) {
        results.push(CaseResult {
            id: case.id.clone(),
            kind: case.kind.clone(),
            q_type_id: out.q_type_id,
            opt_keys: out.opt_keys,
            q_span: out.q_span,
            o_spans: out.o_spans,
            logits: out.logits,
            probs: out.probs,
            p_true: out.p_true,
            pooled_emb_head4: out.pooled_embedding.into_iter().take(4).collect(),
        });
    }

    let report = ParityReport {
        dtype: dtype_str,
        load_ms,
        infer_ms,
        selected_indices: pipeline.selected_indices,
        results,
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)
        .with_context(|| format!("writing {}", out_json.display()))?;
    println!(
        "eg2_decisions_parity ok: dtype={:?} cases={} load_ms={:.1} infer_ms={:.1} out={}",
        dtype,
        report.results.len(),
        load_ms,
        infer_ms,
        out_json.display()
    );
    Ok(())
}
