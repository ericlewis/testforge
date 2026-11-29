use anyhow::{bail, Result};
use candle_core::{DType, Device};
use clap::Parser;
use std::net::SocketAddr;
use std::sync::Arc;
use tracing::info;

use herb_serve::api::{build_router, AppState};
use herb_serve::batcher::{BatcherConfig, DynamicBatcher};
use herb_serve::model::HerbEngine;
use herb_serve::render::OverflowPolicy;

#[derive(Debug, Parser)]
#[command(name = "herb-serve", about = "Zero-Python Rust inference server for Herb typed decision models")]
struct Args {
    /// Local model directory or Hugging Face repo ID (e.g. ericlewis/herb-150m)
    #[arg(long, env = "HF_MODEL_DIR", default_value = "/repository")]
    model_dir: String,

    #[arg(long, env = "HOST", default_value = "0.0.0.0")]
    host: String,

    #[arg(long, env = "PORT", default_value_t = 8000)]
    port: u16,

    /// Device selection: auto, cuda, metal, cpu
    #[arg(long, env = "HERB_DEVICE", default_value = "auto")]
    device: String,

    /// Compute dtype: auto, bf16, fp16, fp32
    #[arg(long, env = "HERB_DTYPE", default_value = "auto")]
    dtype: String,

    #[arg(long, env = "HERB_DEFAULT_ORDERS", default_value_t = 1)]
    default_orders: usize,

    #[arg(long, env = "HERB_MAX_SEQ_LEN")]
    max_seq_len: Option<usize>,

    #[arg(long, env = "HERB_STANDARD_MAX_SEQ_LEN")]
    standard_max_seq_len: Option<usize>,

    #[arg(long, env = "HERB_LONG_CONTEXT_MAX_SEQ_LEN")]
    long_context_max_seq_len: Option<usize>,

    #[arg(long, env = "HERB_ON_OVERFLOW", default_value = "truncate")]
    on_overflow: String,

    #[arg(long, env = "HERB_MAX_BATCH_SIZE", default_value_t = 32)]
    max_batch_size: usize,

    #[arg(long, env = "HERB_MAX_BATCH_TOKENS", default_value_t = 32768)]
    max_batch_tokens: usize,

    /// Microseconds to coalesce concurrent requests into one GPU batch (0 disables wait)
    #[arg(long, env = "HERB_BATCH_WAIT_US", default_value_t = 500)]
    batch_wait_us: u64,

    #[arg(long, env = "HERB_MODEL_NAME")]
    model_name: Option<String>,

    #[arg(long, env = "HERB_MODEL_ALIASES")]
    model_aliases: Option<String>,

    #[arg(long, env = "HERB_MODEL_DESCRIPTION")]
    model_description: Option<String>,

    #[arg(long, env = "HERB_MODEL_RELEASE_DATE")]
    model_release_date: Option<String>,

    #[arg(long, env = "HERB_ALLOW_ANY_MODEL", default_value_t = false)]
    allow_any_model: bool,

    #[arg(long, env = "HERB_API_KEY")]
    api_key: Option<String>,

    #[arg(long, env = "HERB_API_KEYS")]
    api_keys: Option<String>,
}

fn select_device(spec: &str) -> Result<(Device, String)> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok((Device::Cpu, "cpu".into())),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let dev = Device::new_cuda(0)?;
                Ok((dev, "cuda:0".into()))
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("HERB_DEVICE=cuda requested, but herb-serve was built without `--features cuda`")
            }
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                let dev = Device::new_metal(0)?;
                Ok((dev, "metal:0".into()))
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("HERB_DEVICE=metal requested, but herb-serve was built without `--features metal`")
            }
        }
        "auto" | "" => {
            #[cfg(feature = "cuda")]
            if let Ok(dev) = Device::new_cuda(0) {
                return Ok((dev, "cuda:0".into()));
            }
            #[cfg(feature = "metal")]
            if let Ok(dev) = Device::new_metal(0) {
                return Ok((dev, "metal:0".into()));
            }
            Ok((Device::Cpu, "cpu".into()))
        }
        other => bail!("Unsupported HERB_DEVICE={other:?}; expected auto, cuda, metal, or cpu"),
    }
}

fn select_dtype(spec: &str, device: &Device) -> Result<DType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => {
            if device.is_cuda() {
                Ok(DType::BF16)
            } else {
                Ok(DType::F32)
            }
        }
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "fp16" | "f16" | "float16" => Ok(DType::F16),
        "fp32" | "f32" | "float32" => Ok(DType::F32),
        other => bail!("Unsupported HERB_DTYPE={other:?}; expected auto, bf16, fp16, or fp32"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let (device, device_label) = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let on_overflow = OverflowPolicy::parse(&args.on_overflow)?;

    info!(
        model_dir = %args.model_dir,
        device = %device_label,
        dtype = ?dtype,
        "Loading Herb decision model..."
    );
    let t0 = std::time::Instant::now();
    let engine = Arc::new(HerbEngine::load(
        &args.model_dir,
        device,
        dtype,
        args.long_context_max_seq_len.or(args.max_seq_len),
        args.model_name.as_deref(),
        args.model_aliases.as_deref(),
        args.model_description.as_deref(),
        args.model_release_date.as_deref(),
        args.allow_any_model,
    )?);
    info!(
        elapsed_ms = t0.elapsed().as_millis(),
        model = %engine.catalog.model_name,
        layers = engine.backbone.num_layers,
        "Model loaded"
    );

    let max_seq_len = args
        .max_seq_len
        .or(engine.decision_config.max_seq_len)
        .unwrap_or(16384);
    let long_context_max_seq_len = args
        .long_context_max_seq_len
        .or(engine.decision_config.max_position_window)
        .or(Some(engine.backbone.max_pos));

    let mut api_keys = Vec::new();
    if let Some(k) = args.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        api_keys.push(k.to_string());
    }
    if let Some(raw) = args.api_keys.as_deref() {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !api_keys.iter().any(|k| k == trimmed) {
                api_keys.push(trimmed.to_string());
            }
        }
    }

    let batcher = DynamicBatcher::spawn(
        engine.clone(),
        BatcherConfig {
            max_batch_size: args.max_batch_size,
            max_batch_tokens: args.max_batch_tokens,
            batch_wait_us: args.batch_wait_us,
            queue_capacity: 1024,
        },
    );

    let state = Arc::new(AppState {
        engine,
        batcher,
        default_orders: args.default_orders.clamp(1, 4),
        max_seq_len,
        standard_max_seq_len: args.standard_max_seq_len,
        long_context_max_seq_len,
        on_overflow,
        api_keys,
        device_label,
    });

    let app = build_router(state);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!(%addr, "Listening for TypeSafe /v1/systemone requests");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received, draining...");
}
