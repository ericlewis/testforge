FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

LABEL org.opencontainers.image.source="https://github.com/ericlewis/testforge"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_MODEL_DIR=/repository \
    TOKENIZERS_PARALLELISM=false \
    TRITON_CACHE_DIR=/tmp/triton_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc \
      g++ \
      libsndfile1 \
      python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --break-system-packages -r /app/requirements.txt

COPY handler.py /app/handler.py
COPY server.py /app/server.py

EXPOSE 8000

CMD ["uvicorn", "--app-dir", "/app", "server:app", "--host", "0.0.0.0", "--port", "8000"]
