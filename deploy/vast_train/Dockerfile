# syntax=docker/dockerfile:1.7
# Pre-baked Vast.ai Blackwell/Hopper Omni Training Image (`ghcr.io/ericlewis/herb-train:latest`)
# Eliminates runtime pip/uv bootstrap and adds single-stream fast_cache .tar.zst hydration in onstart.sh.

ARG BASE_IMAGE=vastai/pytorch:2.14.1-cu132-cuda-13.2-mini-py312-2026-11-20
FROM ${BASE_IMAGE}

ARG INSTALL_KARPO=0
ARG KARPO_REF=c52d3507a254d3ad8423726c6bc6568c99113e7d
ARG INSTALL_FLASH_ATTN=0
ARG FLASH_ATTN_VERSION=2.8.3.post2
ARG FLASH_ATTN_CUDA_ARCHS="90;100;120"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/workspace/testforge/src \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    HF_XET_HIGH_PERFORMANCE=1 \
    TRITON_CACHE_DIR=/tmp/triton_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
      rsync \
      zstd \
      git \
      jq \
      tmux \
      openssh-client \
      curl \
      ca-certificates \
      libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN if ! command -v uv >/dev/null 2>&1; then \
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; \
    fi

# Core multimodal + EmbeddingGemma-2 + Xet fast-sync stack (torch 2.14.1+cu132 + torchvision come from BASE_IMAGE)
RUN uv pip install --python /venv/main/bin/python --no-cache \
      "transformers>=5.24.1" \
      "accelerate>=1.16.0" \
      "huggingface_hub>=2.5.0" \
      "hf_xet>=1.8.0" \
      "av>=14.0.0" \
      "soundfile>=0.14.0" \
      "pillow>=13.0.0" \
      "pyarrow>=23.0.0" \
      "safetensors>=0.8.0" \
      "datasets>=4.3.0" \
      "scipy>=1.18.0" \
      "scikit-learn>=1.7.0" \
      sentencepiece \
      protobuf \
      "httpx>=0.28.0" \
      pytest

RUN if [ "${INSTALL_KARPO}" = "1" ]; then \
      uv pip install --python /venv/main/bin/python --no-cache --no-deps \
        "git+https://github.com/machinepulse-ai/karpo-decision@${KARPO_REF}"; \
    fi

# Optional flash-attn build (PyTorch 2.14.1+cu132 already includes Flash SDPA; enable on multi-core builders with nvcc)
RUN if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then \
      if ! command -v nvcc >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-13-2 cuda-cudart-dev-13-2 \
        && rm -rf /var/lib/apt/lists/*; \
      fi && \
      uv pip install --python /venv/main/bin/python --no-cache ninja packaging wheel psutil && \
      MAX_JOBS=2 FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS}" \
      uv pip install --python /venv/main/bin/python --no-cache --no-build-isolation \
        "flash-attn==${FLASH_ATTN_VERSION}"; \
    fi

WORKDIR /workspace/testforge
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY workflows/ ./workflows/

RUN uv pip install --python /venv/main/bin/python --no-cache --no-deps -e /workspace/testforge

COPY deploy/vast_train/onstart.sh /usr/local/bin/testforge-onstart.sh
RUN chmod +x /usr/local/bin/testforge-onstart.sh && touch /tmp/pip_onstart.done
