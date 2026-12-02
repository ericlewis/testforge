#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/testforge /dev/shm/data /dev/shm/models /dev/shm/logs /dev/shm/tmp \
         /dev/shm/bucket/data_packs /dev/shm/bucket/eval_harness /dev/shm/work/hf_cache /tmp/triton_cache
ln -sfn /dev/shm/bucket /root/bucket
ln -sfn /dev/shm/bucket/data_packs /dev/shm/data_packs
ln -sfn /dev/shm/bucket/eval_harness /dev/shm/eval_harness

# Propagate container-level HF_TOKEN and runtime env into non-interactive SSH logins (never print token)
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  HF_LINE=$(tr '\0' '\n' < /proc/1/environ | grep -m1 '^HF_TOKEN=' || true)
  if [ -n "${HF_LINE}" ]; then
    export HF_TOKEN="${HF_LINE#HF_TOKEN=}"
  fi
  unset HF_LINE
fi
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface /dev/shm/work/hf_cache
  printf '%s' "${HF_TOKEN}" > /root/.cache/huggingface/token
  printf '%s' "${HF_TOKEN}" > /dev/shm/work/hf_cache/token
  chmod 600 /root/.cache/huggingface/token /dev/shm/work/hf_cache/token
  grep -q '^HF_TOKEN=' /etc/environment 2>/dev/null || printf 'HF_TOKEN=%s\n' "${HF_TOKEN}" >> /etc/environment
fi
for kv in \
  "HF_XET_HIGH_PERFORMANCE=1" \
  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
  "TOKENIZERS_PARALLELISM=false" \
  "PYTHONPATH=/workspace/testforge/src" \
  "TRITON_CACHE_DIR=/tmp/triton_cache"; do
  k="${kv%%=*}"
  grep -q "^${k}=" /etc/environment 2>/dev/null || printf '%s\n' "${kv}" >> /etc/environment
done

if [ -n "${SYNC_SSH_PUBKEY:-}" ]; then
  mkdir -p /root/.ssh
  chmod 700 /root/.ssh
  touch /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  grep -qxF "${SYNC_SSH_PUBKEY}" /root/.ssh/authorized_keys || printf '%s\n' "${SYNC_SSH_PUBKEY}" >> /root/.ssh/authorized_keys
fi

# Optionally update /workspace/testforge without failing private/offline boots
if [ -n "${TESTFORGE_GIT_REPO:-}" ]; then
  GIT_REF="${TESTFORGE_GIT_REF:-main}"
  (
    cd /workspace/testforge
    if [ ! -d .git ]; then
      git init -q
      git remote add origin "${TESTFORGE_GIT_REPO}"
    fi
    git fetch --depth 1 origin "${GIT_REF}" && git reset --hard FETCH_HEAD
  ) || echo "[herb-train-onstart] WARN: git update skipped (private/offline or unreachable)"
fi

BUCKET_URI=""
if [ -n "${HF_BUCKET:-}" ]; then
  BUCKET_URI="${HF_BUCKET}"
  case "${BUCKET_URI}" in
    hf://buckets/*) ;;
    *) BUCKET_URI="hf://buckets/${BUCKET_URI#hf://}" ;;
  esac
  BUCKET_URI="${BUCKET_URI%/}"
fi
BUCKET_DEST="${HF_BUCKET_DEST:-/dev/shm/bucket}"
mkdir -p "${BUCKET_DEST}"

# Single-stream .tar.zst fast_cache hydration (avoids multi-minute loose-file sync tax)
if [ -n "${BUCKET_URI}" ] && [ -n "${HF_FAST_CACHE_ARCHIVES:-}" ]; then
  ARCHIVES_NORM=$(printf '%s' "${HF_FAST_CACHE_ARCHIVES}" | tr ',' ' ')
  for arch in ${ARCHIVES_NORM}; do
    arch="${arch##*/}"
    tmp_arch="/dev/shm/tmp/${arch}"
    echo "[herb-train-onstart] Hydrating fast_cache/${arch} -> ${BUCKET_DEST}"
    if /venv/main/bin/hf buckets cp "${BUCKET_URI}/fast_cache/${arch}" "${tmp_arch}"; then
      zstd -dc "${tmp_arch}" | tar -xf - -C "${BUCKET_DEST}"
      rm -f "${tmp_arch}"
    else
      echo "[herb-train-onstart] WARN: fast_cache archive missing or failed: ${arch}"
    fi
  done
fi

# Selective bucket subpath sync (opt-in root sync only via HF_BUCKET_SYNC_ROOT=1 to protect /dev/shm)
if [ -n "${BUCKET_URI}" ] && [ "${HF_BUCKET_SYNC_ON_START:-1}" != "0" ]; then
  if [ -n "${HF_BUCKET_SUBPATHS:-}" ]; then
    SUBS_NORM=$(printf '%s' "${HF_BUCKET_SUBPATHS}" | tr ',' ' ')
    for sub in ${SUBS_NORM}; do
      sub="${sub#/}"
      mkdir -p "${BUCKET_DEST}/${sub}"
      /venv/main/bin/hf buckets sync --ignore-existing "${BUCKET_URI}/${sub}" "${BUCKET_DEST}/${sub}" \
        || echo "[herb-train-onstart] WARN: bucket sync skipped for ${sub}"
    done
  elif [ "${HF_BUCKET_SYNC_ROOT:-0}" = "1" ]; then
    /venv/main/bin/hf buckets sync --ignore-existing "${BUCKET_URI}" "${BUCKET_DEST}" \
      || echo "[herb-train-onstart] WARN: root bucket sync skipped or failed"
  fi
fi

if [ -n "${HF_MODEL_REPOS:-}" ] && [ "${HF_MODEL_SYNC_ON_START:-1}" != "0" ]; then
  for repo in ${HF_MODEL_REPOS}; do
    model_dest="/dev/shm/models/${repo##*/}"
    mkdir -p "${model_dest}"
    /venv/main/bin/hf download "${repo}" --repo-type model --local-dir "${model_dest}" \
      || echo "[herb-train-onstart] WARN: model download failed for ${repo}"
  done
fi

touch /tmp/pip_onstart.done
/venv/main/bin/python - <<'PY'
import torch, transformers, accelerate, av, soundfile, pyarrow, safetensors, huggingface_hub
from PIL import Image
print(
    f"torch={torch.__version__} cuda={torch.version.cuda} flash_sdp={torch.backends.cuda.flash_sdp_enabled()} "
    f"gpus={torch.cuda.device_count()} transformers={transformers.__version__} accelerate={accelerate.__version__} "
    f"av={av.__version__} soundfile={soundfile.__version__} pillow={Image.__version__} "
    f"pyarrow={pyarrow.__version__} safetensors={safetensors.__version__} hf_hub={huggingface_hub.__version__}"
)
PY
df -h / /dev/shm
echo "TESTFORGE_NODE_READY"
