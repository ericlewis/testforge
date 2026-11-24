# syntax=docker/dockerfile:1
ARG BASE_IMAGE=vastai/pytorch:2.14.1-cu132-cuda-13.2-mini-py312-2026-11-20
FROM ${BASE_IMAGE}

ARG INSTALL_KARPO=1
ARG KARPO_REF=c52d3507a254d3ad8423726c6bc6568c99113e7d
ARG INSTALL_FLASH_ATTN=0
ARG FLASH_ATTN_VERSION=2.8.1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/workspace/testforge/src \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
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
    && rm -rf /var/lib/apt/lists/*

RUN if ! command -v uv >/dev/null 2>&1; then \
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; \
    fi

RUN uv pip install --python /venv/main/bin/python --no-cache \
      "transformers==5.24.0" \
      "pyarrow>=23.0.0" \
      "safetensors>=0.8.0" \
      "datasets>=4.3.0" \
      "accelerate>=1.15.0" \
      "scipy>=1.18.0" \
      "scikit-learn>=1.7.0" \
      sentencepiece \
      protobuf \
      huggingface_hub \
      hf_transfer \
      "httpx>=0.28.0" \
      pytest

RUN if [ "${INSTALL_KARPO}" = "1" ]; then \
      uv pip install --python /venv/main/bin/python --no-cache --no-deps \
        "git+https://github.com/machinepulse-ai/karpo-decision@${KARPO_REF}"; \
    fi

RUN if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then \
      uv pip install --python /venv/main/bin/python --no-cache ninja packaging wheel \
      && uv pip install --python /venv/main/bin/python --no-cache --no-build-isolation \
        "flash-attn==${FLASH_ATTN_VERSION}"; \
    fi

WORKDIR /workspace/testforge
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY workflows/ ./workflows/

RUN uv pip install --python /venv/main/bin/python --no-cache --no-deps -e /workspace/testforge

COPY docker/onstart.sh /usr/local/bin/testforge-onstart.sh
RUN chmod +x /usr/local/bin/testforge-onstart.sh
