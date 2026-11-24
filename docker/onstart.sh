#!/usr/bin/env bash
set -euo pipefail

mkdir -p /dev/shm/data /dev/shm/models /dev/shm/logs /dev/shm/tmp /tmp/triton_cache

# Authorize optional peer-sync SSH public key injected at container launch
if [ -n "${SYNC_SSH_PUBKEY:-}" ]; then
  mkdir -p /root/.ssh
  chmod 700 /root/.ssh
  touch /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  grep -qxF "${SYNC_SSH_PUBKEY}" /root/.ssh/authorized_keys || printf '%s\n' "${SYNC_SSH_PUBKEY}" >> /root/.ssh/authorized_keys
fi

# Optionally update /workspace/testforge without failing offline boots
if [ -n "${TESTFORGE_GIT_REPO:-}" ]; then
  GIT_REF="${TESTFORGE_GIT_REF:-main}"
  (
    cd /workspace/testforge
    if [ ! -d .git ]; then
      git init -q
      git remote add origin "${TESTFORGE_GIT_REPO}"
    fi
    git fetch --depth 1 origin "${GIT_REF}" && git reset --hard FETCH_HEAD
  ) || echo "[testforge-onstart] WARN: git update skipped (offline or unreachable)"
fi

# Optionally pull private Hugging Face Storage Bucket artifacts into /dev/shm on boot
if [ -n "${HF_BUCKET:-}" ] && [ "${HF_BUCKET_SYNC_ON_START:-1}" != "0" ]; then
  BUCKET_URI="${HF_BUCKET}"
  case "${BUCKET_URI}" in
    hf://buckets/*) ;;
    *) BUCKET_URI="hf://buckets/${BUCKET_URI#hf://}" ;;
  esac
  BUCKET_URI="${BUCKET_URI%/}"
  BUCKET_DEST="${HF_BUCKET_DEST:-/dev/shm/bucket}"
  mkdir -p "${BUCKET_DEST}"

  if [ -n "${HF_BUCKET_SUBPATHS:-}" ]; then
    for sub in ${HF_BUCKET_SUBPATHS}; do
      sub="${sub#/}"
      mkdir -p "${BUCKET_DEST}/${sub}"
      /venv/main/bin/hf buckets sync --ignore-existing "${BUCKET_URI}/${sub}" "${BUCKET_DEST}/${sub}" \
        || echo "[testforge-onstart] WARN: bucket sync skipped for ${sub}"
    done
  else
    /venv/main/bin/hf buckets sync --ignore-existing "${BUCKET_URI}" "${BUCKET_DEST}" \
      || echo "[testforge-onstart] WARN: bucket sync skipped or failed"
  fi
fi

/venv/main/bin/python - <<'PY'
import torch
import transformers
import testforge

def _ver(mod_name: str) -> str:
    try:
        m = __import__(mod_name)
        return getattr(m, "__version__", "installed")
    except Exception:
        return "not-installed"

print(
    f"torch={torch.__version__} cuda={torch.version.cuda} gpus={torch.cuda.device_count()} "
    f"transformers={transformers.__version__} testforge={getattr(testforge, '__name__', 'ok')} "
    f"karpo_decision={_ver('karpo_decision')} hf_xet={_ver('hf_xet')} flash_attn={_ver('flash_attn')}"
)
PY

df -h / /dev/shm
echo "TESTFORGE_NODE_READY"
