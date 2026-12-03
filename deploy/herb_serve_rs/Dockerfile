# syntax=docker/dockerfile:1.7
# Multi-stage CUDA 12.6 + slim hdim=64(bf16)+128 FlashAttention-2 Rust serving image for Herb decision models.
# Compatible with Hugging Face Dedicated Inference Endpoints (HF_MODEL_DIR=/repository, port 8000, GET /health).

ARG CUDA_COMPUTE_CAP=89
ARG CARGO_FEATURES=cuda,flash-attn
ARG TARGET_CACHE_ID=default

FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

# Immutable OS + Rust toolchain layer (never invalidated by CUDA_COMPUTE_CAP / Cargo.toml / src edits)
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

ARG CUDA_COMPUTE_CAP
ARG CARGO_FEATURES=cuda,flash-attn
ARG TARGET_CACHE_ID=default
ENV CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP} \
    RAYON_NUM_THREADS=2 \
    CANDLE_FLASH_ATTN_BUILD_DIR=/build/.fa_cache

WORKDIR /build
COPY scripts/trim_fa2.py ./scripts/trim_fa2.py

# Fetch candle-flash-attn 0.11.1 and trim to Herb's 4 inference-only hdim=64(bf16)+128 .cu files when flash-attn is enabled
RUN FEATURES_CLEAN=$(printf '%s' "${CARGO_FEATURES}" | tr -d '[:space:]'); \
    case ",${FEATURES_CLEAN}," in \
      *,flash-attn,*) \
        mkdir -p /build/vendor \
        && curl -sSL https://static.crates.io/crates/candle-flash-attn/candle-flash-attn-0.11.1.crate \
           | tar -xz -C /build/vendor \
        && mv /build/vendor/candle-flash-attn-0.11.1 /build/vendor/candle-flash-attn \
        && python3 /build/scripts/trim_fa2.py /build/vendor/candle-flash-attn \
        ;; \
    esac

COPY Cargo.toml Cargo.lock ./

# Pre-compile all ~350 Cargo deps + candle-kernels + trimmed libflashattention.a into an
# image layer cached directly by BuildKit `type=gha,mode=max` (note: BuildKit `--mount=type=cache`
# is ephemeral on GitHub-hosted runners and is NOT exported into `type=gha` caches).
# Keeping /build/target, /build/.fa_cache, and /root/.cargo/registry in this layer means edits to
# `src/**` skip dependency + CUDA kernel + FlashAttention-2 compilation completely.
RUN set -eu; \
    FEATURES_CLEAN=$(printf '%s' "${CARGO_FEATURES}" | tr -d '[:space:]'); \
    mkdir -p /build/src /build/.fa_cache; \
    printf 'pub fn _herb_deps_cache_stub() {}\n' > /build/src/lib.rs; \
    printf 'fn main() {}\n' > /build/src/main.rs; \
    set -- --release --bin herb-serve --features "${FEATURES_CLEAN}"; \
    case ",${FEATURES_CLEAN}," in \
      *,flash-attn,*) \
        set -- "$@" --config 'patch.crates-io.candle-flash-attn.path="/build/vendor/candle-flash-attn"'; \
        ;; \
    esac; \
    cargo build "$@"; \
    rm -rf /build/src \
           /build/target/release/.fingerprint/herb-serve-* \
           /build/target/release/herb-serve \
           /build/target/release/deps/herb_serve* \
           /build/target/release/deps/libherb_serve*

COPY src ./src

# Incremental build of herb-serve crate only against cached dependencies (--frozen --offline).
RUN set -eu; \
    FEATURES_CLEAN=$(printf '%s' "${CARGO_FEATURES}" | tr -d '[:space:]'); \
    touch /build/src/lib.rs /build/src/main.rs; \
    set -- --release --frozen --offline --bin herb-serve --features "${FEATURES_CLEAN}"; \
    case ",${FEATURES_CLEAN}," in \
      *,flash-attn,*) \
        set -- "$@" --config 'patch.crates-io.candle-flash-attn.path="/build/vendor/candle-flash-attn"'; \
        ;; \
    esac; \
    cargo build "$@"; \
    cp /build/target/release/herb-serve /build/herb-serve; \
    test "$(stat -c%s /build/herb-serve)" -gt 5000000; \
    grep -aq "Zero-Python Rust inference server" /build/herb-serve

RUN strip --strip-debug /build/herb-serve \
    && mkdir -p /build/cuda_libs \
    && for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcurand.so.10; do \
         cp -L "/usr/local/cuda/lib64/${lib}" "/build/cuda_libs/${lib}"; \
       done

# Ultra-slim runtime (~325 MB vs 1.55 GB cuda:runtime): exact Ubuntu 24.04 glibc 2.39 ABI + only the 4 CUDA libs candle uses
FROM ubuntu:24.04

ARG CARGO_FEATURES=cuda,flash-attn

LABEL org.opencontainers.image.source="https://github.com/ericlewis/testforge"

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    HF_MODEL_DIR=/repository \
    HOST=0.0.0.0 \
    PORT=8000 \
    HERB_DEVICE=cuda \
    HERB_DTYPE=auto \
    HERB_BATCH_WAIT_US=500

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/cuda_libs/ /usr/local/cuda/lib64/
RUN ln -s libcudart.so.12 /usr/local/cuda/lib64/libcudart.so \
    && ln -s libcublas.so.12 /usr/local/cuda/lib64/libcublas.so \
    && ln -s libcublasLt.so.12 /usr/local/cuda/lib64/libcublasLt.so \
    && ln -s libcurand.so.10 /usr/local/cuda/lib64/libcurand.so \
    && echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda.conf \
    && ldconfig

COPY --from=builder /build/herb-serve /usr/local/bin/herb-serve

# Fail at build time if any non-driver shared library is missing or the binary is a stub
RUN ls -lh /usr/local/bin/herb-serve /usr/local/cuda/lib64/ \
    && ldd /usr/local/bin/herb-serve \
    && ! (ldd /usr/local/bin/herb-serve /usr/local/cuda/lib64/*.so.* | grep -v "libcuda.so.1" | grep "not found") \
    && test "$(stat -c%s /usr/local/bin/herb-serve)" -gt 5000000 \
    && grep -aq "Zero-Python Rust inference server" /usr/local/bin/herb-serve \
    && FEATURES_CLEAN=$(printf '%s' "${CARGO_FEATURES}" | tr -d '[:space:]') \
    && case ",${FEATURES_CLEAN}," in \
         *,flash-attn,*) grep -aq "run_mha" /usr/local/bin/herb-serve ;; \
       esac

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/herb-serve"]
