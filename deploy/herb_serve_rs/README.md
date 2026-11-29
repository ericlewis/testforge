# `herb-serve` — Zero-Python Rust Inference Server for Herb Decision Models

Standalone Rust (`axum` + `tokio` + `tokenizers` + `candle` + `candle-flash-attn`) server for **Herb** (`UltrabertModel` + `HybridSetAttentionHead`).

## Highlights
- **Exact TypeSafe OpenAPI 3.1.0 contract:** `POST /v1/systemone`, `GET /v1/models`, `GET /health`, plus `POST /v1/predict`.
- **Direct `safetensors` + `tokenizer.json` loading:** Point `--model-dir` at a local directory or a Hugging Face Hub repo (`ericlewis/herb-150m`).
- **Ragged FlashAttention-2 on CUDA (`--features cuda,flash-attn`):** Uses `flash_attn_varlen_windowed` with zero padding waste and native bidirectional sliding window (`w = 128`).
- **Span-window scalar-mix slicing:** Slices the 12 tapped backbone layers down to `[q_start..last_o_end]` before `LayerScalarMix` (mathematically exact, cuts scalar-mix FLOPs/memory by 10–50× on long states).
- **Token-budgeted dynamic micro-batching:** Coalesces concurrent HTTP requests and multi-question bursts on a dedicated inference thread (no GIL, no global lock serialization).

## Local Build & Run

```bash
# CPU
cargo build --release --manifest-path deploy/herb_serve_rs/Cargo.toml
./deploy/herb_serve_rs/target/release/herb-serve --model-dir ericlewis/herb-150m --port 8000

# Apple Silicon (Metal)
cargo build --release --manifest-path deploy/herb_serve_rs/Cargo.toml --features metal
./deploy/herb_serve_rs/target/release/herb-serve --model-dir ericlewis/herb-150m --device metal --port 8000

# NVIDIA CUDA + FlashAttention-2 (unpadded varlen)
CUDA_COMPUTE_CAP=89 cargo build --release --manifest-path deploy/herb_serve_rs/Cargo.toml --features cuda,flash-attn
```

## Docker (HF Dedicated Inference Endpoint)

```bash
docker build -t herb-serve-rs:cu126 \
  --build-arg CUDA_COMPUTE_CAP=89 \
  deploy/herb_serve_rs
```

## Verification & Python Parity Benchmark

```bash
cargo test --manifest-path deploy/herb_serve_rs/Cargo.toml
PYTHONPATH=src uv run --with torch --with safetensors --with tokenizers --with fastapi --with uvicorn --with httpx \
  python deploy/herb_serve_rs/scripts/verify_parity.py \
  --binary deploy/herb_serve_rs/target/release/herb-serve
```
