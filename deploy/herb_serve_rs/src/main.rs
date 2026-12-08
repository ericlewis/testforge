use anyhow::{bail, Result};
use candle_core::{DType, Device};
use clap::Parser;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tracing::info;

use herb_serve::api::{build_router, AppState};
use herb_serve::batcher::{BatcherConfig, DynamicBatcher};
use herb_serve::model::HerbEngine;
use herb_serve::render::{OverflowPolicy, SequencePass, QTYPE_NOUL};

#[cfg(target_os = "linux")]
fn enable_tcp_quickack(stream: &TcpStream) {
    use std::os::fd::AsRawFd;
    const IPPROTO_TCP: i32 = 6;
    const TCP_QUICKACK: i32 = 12;
    extern "C" {
        fn setsockopt(
            sockfd: i32,
            level: i32,
            optname: i32,
            optval: *const std::ffi::c_void,
            optlen: u32,
        ) -> i32;
    }
    let val: i32 = 1;
    unsafe {
        let _ = setsockopt(
            stream.as_raw_fd(),
            IPPROTO_TCP,
            TCP_QUICKACK,
            (&val as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn enable_tcp_quickack(_stream: &TcpStream) {}

/// `TcpStream` wrapper that sets `TCP_NODELAY` and re-arms Linux `TCP_QUICKACK`
/// whenever a read transitions to `Poll::Pending` mid-request (e.g. split HTTP/1.1
/// headers + body from ingress proxies), eliminating 40ms `TCP_DELACK_MIN` stalls
/// on both fresh and keep-alive connections.
struct QuickAckStream {
    inner: TcpStream,
    saw_read: bool,
}

impl QuickAckStream {
    fn new(inner: TcpStream) -> Self {
        let _ = inner.set_nodelay(true);
        enable_tcp_quickack(&inner);
        Self {
            inner,
            saw_read: false,
        }
    }
}

impl AsyncRead for QuickAckStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let res = Pin::new(&mut self.inner).poll_read(cx, buf);
        match &res {
            Poll::Ready(Ok(())) if buf.filled().len() > before => {
                self.saw_read = true;
            }
            Poll::Pending if self.saw_read => {
                self.saw_read = false;
                enable_tcp_quickack(&self.inner);
            }
            _ => {}
        }
        res
    }
}

impl AsyncWrite for QuickAckStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.saw_read = false;
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.saw_read = false;
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

struct QuickAckTcpListener(TcpListener);

impl axum::serve::Listener for QuickAckTcpListener {
    type Io = QuickAckStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.0.accept().await {
                Ok((stream, addr)) => return (QuickAckStream::new(stream), addr),
                Err(err) => {
                    tracing::warn!(error = %err, "TCP accept error; backing off briefly");
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.0.local_addr()
    }
}

fn run_startup_warmup(engine: &HerbEngine) -> Result<()> {
    if let Some(ref eg2) = engine.eg2 {
        let (_meta, passes) = eg2.prepare_noul_passes(
            &serde_json::json!("warmup state"),
            Some(&serde_json::Value::String("Is this valid?".to_string())),
            None,
            None,
            engine.media_max_pos(),
            OverflowPolicy::Truncate,
            None,
        )?;
        let _ = eg2.score_batch(&passes, true)?;
        if engine.backbone.is_none() || engine.head.is_none() {
            return Ok(());
        }
    }
    let sep = engine.tokenizer.sep_id.unwrap_or(1);
    let bos = engine.tokenizer.bos_id.unwrap_or(sep);
    let ids = vec![
        bos, 1, 1, sep, 1, 1, 1, sep, 1, 1, sep, 1, 1, sep, 1, 1,
    ];
    let pass = SequencePass {
        unpadded_len: ids.len(),
        input_ids: ids,
        q_span: (4, 7),
        o_spans: vec![(8, 10), (11, 13)],
        q_type_id: QTYPE_NOUL,
        truncated: false,
        dropped_state_tokens: 0,
        media: None,
        raw_q_ids: None,
        raw_o_ids: None,
        adapter: None,
    };
    let _ = engine.score_batch(&[pass], true)?;
    Ok(())
}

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

    /// Adaptive multi-order logit-margin threshold (e.g. 2.0 with HERB_DEFAULT_ORDERS=2):
    /// only runs reversed/rotated choice permutations when pass-1 (top1 - top2) < orders_margin.
    /// 0.0 disables adaptive gating and runs all `default_orders` unconditionally.
    #[arg(long, env = "HERB_ORDERS_MARGIN", default_value_t = 0.0)]
    orders_margin: f32,

    /// Maximum total pass tokens for batching multi-order choice permutations inline in a single
    /// GPU call even when `HERB_ORDERS_MARGIN > 0` (eliminates 2nd sequential GPU round-trip on
    /// short prompts: ~1.9x faster on low-margin prompts for ~+0.5ms on high-margin prompts).
    /// 0 disables inline batching and always defers extra permutations behind margin gating.
    #[arg(long, env = "HERB_ORDERS_INLINE_MAX_TOKENS", default_value_t = 512)]
    orders_inline_max_tokens: usize,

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

    /// Run a tiny dummy forward pass at startup to warm CUDA/cuBLAS/FA2 kernels before serving
    #[arg(long, env = "HERB_WARMUP", default_value_t = true, action = clap::ArgAction::Set)]
    warmup: bool,

    #[arg(long, env = "HERB_API_KEY")]
    api_key: Option<String>,

    #[arg(long, env = "HERB_API_KEYS")]
    api_keys: Option<String>,

    /// Optional directory containing `span_{mode}.safetensors` adapters (defaults to `<model_dir>/adapters` if present)
    #[arg(long, env = "HERB_SPAN_ADAPTERS_DIR")]
    span_adapters_dir: Option<std::path::PathBuf>,

    /// Optional path to `router_lora.safetensors` adapter (defaults to `<model_dir>/adapters/router_lora.safetensors` if present)
    #[arg(long, env = "HERB_ROUTER_ADAPTER_PATH")]
    router_adapter_path: Option<std::path::PathBuf>,

    /// Optional path to `box_lora.safetensors` adapter (defaults to `<model_dir>/adapters/box_lora.safetensors` if present)
    #[arg(long, env = "HERB_BOX_ADAPTER_PATH")]
    box_adapter_path: Option<std::path::PathBuf>,

    /// Optional path to `guardrail_tool_lora.safetensors` adapter (defaults to `<model_dir>/adapters/guardrail_tool_lora.safetensors` if present)
    #[arg(long, env = "HERB_GUARDRAIL_TOOL_ADAPTER_PATH")]
    guardrail_tool_adapter_path: Option<std::path::PathBuf>,

    /// Optional path to `audio_decision_lora.safetensors` adapter (defaults to `<model_dir>/adapters/audio_decision_lora.safetensors` if present)
    #[arg(long, env = "HERB_AUDIO_ADAPTER_PATH")]
    audio_adapter_path: Option<std::path::PathBuf>,

    /// Optional path to `box_head.safetensors` for Omni v3 `SpatialBoxHeadV3` (defaults to `<model_dir>/adapters/box_head.safetensors` or `<model_dir>/box_head.safetensors`)
    #[arg(long, env = "HERB_BOX_HEAD_PATH")]
    box_head_path: Option<std::path::PathBuf>,

    /// Optional path to `vision_lora.safetensors` (or `omni_v3_trainable.safetensors`) adapter (defaults to `<model_dir>/adapters/vision_lora.safetensors` if present)
    #[arg(long, env = "HERB_VISION_ADAPTER_PATH")]
    vision_adapter_path: Option<std::path::PathBuf>,

    /// Enable CUDA Graph bucket capture/replay for fixed-shape backbone passes
    #[arg(long, env = "HERB_CUDA_GRAPH", default_value_t = false, action = clap::ArgAction::SetTrue)]
    enable_cuda_graph: bool,

    /// Enable native cuBLASLt FP8 E4M3FN Tensor Core GEMMs (requires CUDA sm_80+)
    #[arg(long, env = "HERB_NATIVE_FP8_GEMM", default_value_t = false, action = clap::ArgAction::SetTrue)]
    enable_native_fp8: bool,

    /// Opt-in 1x shared-state prefix KV encoding for multi-question text requests (requires CUDA FlashAttention-2; env HERB_PREFIX_KV=1/true)
    #[arg(long, default_value_t = false, action = clap::ArgAction::SetTrue)]
    enable_prefix_kv: bool,
}

fn new_cuda_device(capture_safe: bool) -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        if capture_safe {
            Ok(Device::new_cuda_with_stream(0)?)
        } else {
            Ok(Device::new_cuda(0)?)
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = capture_safe;
        bail!("HERB_DEVICE=cuda requested, but herb-serve was built without `--features cuda`")
    }
}

fn select_device(spec: &str, capture_safe_cuda: bool) -> Result<(Device, String)> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok((Device::Cpu, "cpu".into())),
        "cuda" => {
            let dev = new_cuda_device(capture_safe_cuda)?;
            Ok((dev, "cuda:0".into()))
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
            if let Ok(dev) = new_cuda_device(capture_safe_cuda) {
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

fn cuda_compute_capability_major(device: &Device) -> Option<i32> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
        let cuda_dev = device.as_cuda_device().ok()?;
        let stream = cuda_dev.cuda_stream();
        match stream
            .context()
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        {
            Ok(major) => Some(major),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Failed to query CUDA compute capability major; falling back to BF16"
                );
                None
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        None
    }
}

fn select_dtype_for_cap(spec: &str, is_cuda: bool, cuda_cc_major: Option<i32>) -> Result<DType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => {
            if is_cuda {
                match cuda_cc_major {
                    Some(major) if major < 8 => Ok(DType::F16),
                    _ => Ok(DType::BF16),
                }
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

fn select_dtype(spec: &str, device: &Device) -> Result<DType> {
    let normalized = spec.trim().to_ascii_lowercase();
    let cuda_cc_major = if device.is_cuda() && matches!(normalized.as_str(), "auto" | "") {
        cuda_compute_capability_major(device)
    } else {
        None
    };
    select_dtype_for_cap(spec, device.is_cuda(), cuda_cc_major)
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
    if args.enable_cuda_graph {
        std::env::set_var("HERB_CUDA_GRAPH", "1");
    }
    if args.enable_native_fp8 {
        std::env::set_var("HERB_NATIVE_FP8_GEMM", "1");
    }
    if args.enable_prefix_kv {
        std::env::set_var("HERB_PREFIX_KV", "1");
    }
    let accel = herb_serve::config::AccelConfig::from_env();
    let (device, device_label) = select_device(&args.device, accel.cuda_graph)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let on_overflow = OverflowPolicy::parse(&args.on_overflow)?;

    info!(
        model_dir = %args.model_dir,
        device = %device_label,
        dtype = ?dtype,
        cuda_graph = accel.cuda_graph,
        native_fp8 = accel.native_fp8,
        prefix_kv = accel.prefix_kv,
        "Loading Herb decision model..."
    );
    let t0 = std::time::Instant::now();
    let engine = Arc::new(HerbEngine::load_with_all_adapters(
        &args.model_dir,
        device,
        dtype,
        args.long_context_max_seq_len.or(args.max_seq_len),
        args.model_name.as_deref(),
        args.model_aliases.as_deref(),
        args.model_description.as_deref(),
        args.model_release_date.as_deref(),
        args.allow_any_model,
        args.span_adapters_dir.as_deref(),
        args.router_adapter_path.as_deref(),
        args.box_adapter_path.as_deref(),
        args.guardrail_tool_adapter_path.as_deref(),
        args.audio_adapter_path.as_deref(),
        args.box_head_path.as_deref(),
        args.vision_adapter_path.as_deref(),
    )?);
    info!(
        elapsed_ms = t0.elapsed().as_millis(),
        model = %engine.catalog.model_name,
        layers = engine.num_layers(),
        dual_tower = engine.is_dual_tower(),
        eg2_omni = engine.is_eg2(),
        fusion_mode = ?engine.fusion_mode,
        span_modes = ?engine.span_registry.modes(),
        router = engine.capabilities.router,
        guardrail_tool = engine.capabilities.guardrail_tool,
        vision_lora = engine.vision_lora_loaded,
        box_lora = engine.box_lora_loaded,
        box_v3 = engine.box_head_v3.is_some() || engine.eg2.as_ref().is_some_and(|e| e.box_head.is_some()),
        audio_lora = engine.audio_lora_loaded,
        "Model loaded"
    );

    if args.warmup {
        let tw = std::time::Instant::now();
        if let Err(err) = run_startup_warmup(&engine) {
            tracing::warn!(error = %err, "Startup warmup pass failed (continuing)");
        } else {
            info!(warmup_ms = tw.elapsed().as_millis(), "Startup kernel warmup complete");
        }
    }

    let max_seq_len = args
        .max_seq_len
        .or(engine.decision_config.max_seq_len)
        .unwrap_or_else(|| engine.max_pos());
    let long_context_max_seq_len = args
        .long_context_max_seq_len
        .or(engine.decision_config.max_position_window)
        .or_else(|| Some(engine.max_pos()));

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
        orders_margin: args.orders_margin.max(0.0),
        orders_inline_max_tokens: args.orders_inline_max_tokens,
        max_seq_len,
        standard_max_seq_len: args.standard_max_seq_len,
        long_context_max_seq_len,
        on_overflow,
        api_keys,
        device_label,
        accel,
    });

    let app = build_router(state);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!(%addr, "Listening for TypeSafe /v1/systemone requests");
    let listener = QuickAckTcpListener(TcpListener::bind(addr).await?);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_dtype_selects_f16_for_pre_ampere_cuda() {
        assert_eq!(select_dtype_for_cap("auto", true, Some(7)).unwrap(), DType::F16);
        assert_eq!(select_dtype_for_cap("", true, Some(7)).unwrap(), DType::F16);
        assert_eq!(select_dtype_for_cap("auto", true, Some(6)).unwrap(), DType::F16);
    }

    #[test]
    fn auto_dtype_selects_bf16_for_ampere_and_newer_cuda() {
        assert_eq!(select_dtype_for_cap("auto", true, Some(8)).unwrap(), DType::BF16);
        assert_eq!(select_dtype_for_cap("auto", true, Some(9)).unwrap(), DType::BF16);
        assert_eq!(select_dtype_for_cap("auto", true, Some(12)).unwrap(), DType::BF16);
        assert_eq!(select_dtype_for_cap("auto", true, None).unwrap(), DType::BF16);
    }

    #[test]
    fn auto_dtype_selects_f32_for_non_cuda() {
        assert_eq!(select_dtype_for_cap("auto", false, None).unwrap(), DType::F32);
        assert_eq!(select_dtype("auto", &Device::Cpu).unwrap(), DType::F32);
    }

    #[test]
    fn explicit_dtype_overrides_ignore_device_capability() {
        assert_eq!(select_dtype_for_cap("fp16", true, Some(8)).unwrap(), DType::F16);
        assert_eq!(select_dtype_for_cap("f16", true, Some(9)).unwrap(), DType::F16);
        assert_eq!(select_dtype_for_cap("float16", false, None).unwrap(), DType::F16);
        assert_eq!(select_dtype_for_cap("bf16", true, Some(7)).unwrap(), DType::BF16);
        assert_eq!(select_dtype_for_cap("bfloat16", false, None).unwrap(), DType::BF16);
        assert_eq!(select_dtype_for_cap("fp32", true, Some(7)).unwrap(), DType::F32);
        assert_eq!(select_dtype_for_cap("f32", true, Some(8)).unwrap(), DType::F32);
        assert_eq!(select_dtype_for_cap("float32", true, Some(8)).unwrap(), DType::F32);
        assert!(select_dtype_for_cap("int8", true, Some(8)).is_err());
    }
}
