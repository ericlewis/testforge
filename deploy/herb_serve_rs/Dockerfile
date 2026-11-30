# Multi-stage CUDA 12.6 + slim hdim=64(bf16)+128 FlashAttention-2 Rust serving image for Herb decision models.
# Compatible with Hugging Face Dedicated Inference Endpoints (HF_MODEL_DIR=/repository, port 8000, GET /health).

ARG CUDA_COMPUTE_CAP=89

FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

ARG CUDA_COMPUTE_CAP
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP} \
    RAYON_NUM_THREADS=2 \
    CANDLE_FLASH_ATTN_BUILD_DIR=/build/.fa_cache \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      git \
      pkg-config \
      python3 \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
COPY Cargo.toml ./
COPY scripts/trim_fa2.py ./scripts/trim_fa2.py

# Fetch candle-flash-attn 0.11.1 and trim to Herb's 4 hdim=64(bf16)+128 non-causal .cu files (~12x faster build, ~8x smaller binary)
RUN mkdir -p /build/vendor "${CANDLE_FLASH_ATTN_BUILD_DIR}" \
    && curl -sSL https://static.crates.io/crates/candle-flash-attn/candle-flash-attn-0.11.1.crate \
       | tar -xz -C /build/vendor \
    && mv /build/vendor/candle-flash-attn-0.11.1 /build/vendor/candle-flash-attn \
    && python3 /build/scripts/trim_fa2.py /build/vendor/candle-flash-attn

# Pre-build dependencies (including trimmed candle-flash-attn CUDA kernels) in a cached layer
RUN mkdir -p src \
    && printf 'fn main() {}\n' > src/main.rs \
    && touch src/lib.rs \
    && cargo build --release --features cuda,flash-attn \
       --config 'patch.crates-io.candle-flash-attn.path="/build/vendor/candle-flash-attn"' \
    && rm -rf src target/release/herb-serve target/release/deps/herb_serve* target/release/deps/libherb_serve*

COPY src ./src
RUN rm -rf target/release/.fingerprint/herb-serve-* \
           target/release/herb-serve \
           target/release/deps/herb_serve* \
           target/release/deps/libherb_serve* \
    && find src -type f -exec touch {} + \
    && cargo build --release --features cuda,flash-attn \
       --config 'patch.crates-io.candle-flash-attn.path="/build/vendor/candle-flash-attn"' \
    && test "$(stat -c%s /build/target/release/herb-serve)" -gt 5000000 \
    && grep -aq "Zero-Python Rust inference server" /build/target/release/herb-serve

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

LABEL org.opencontainers.image.source="https://github.com/ericlewis/testforge"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_MODEL_DIR=/repository \
    HOST=0.0.0.0 \
    PORT=8000 \
    HERB_DEVICE=cuda \
    HERB_DTYPE=bf16 \
    HERB_BATCH_WAIT_US=500

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/herb-serve /usr/local/bin/herb-serve

# Fail at build time if any non-driver shared library is missing or the binary is a stub
RUN ls -lh /usr/local/bin/herb-serve \
    && ldd /usr/local/bin/herb-serve \
    && ! (ldd /usr/local/bin/herb-serve | grep -v "libcuda.so.1" | grep "not found") \
    && test "$(stat -c%s /usr/local/bin/herb-serve)" -gt 5000000 \
    && grep -aq "Zero-Python Rust inference server" /usr/local/bin/herb-serve \
    && grep -aq "run_mha" /usr/local/bin/herb-serve

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/herb-serve"]
