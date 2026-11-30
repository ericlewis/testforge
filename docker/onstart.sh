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

verify_and_link_master_tree() {
  local root="$1"
  if [ -f "${root}/SHA256SUMS" ]; then
    (cd "${root}" && sha256sum -c SHA256SUMS --quiet) && echo "[testforge-onstart] SHA256SUMS_OK (${root})" \
      || echo "[testforge-onstart] WARN: SHA256SUMS verification failed (${root})"
  fi

  link_if_present() {
    local src="${root}/$1"
    local dst="$2"
    if [ -f "${src}" ] && { [ ! -e "${dst}" ] || [ -L "${dst}" ]; }; then
      mkdir -p "$(dirname "${dst}")"
      ln -sfn "${src}" "${dst}"
    fi
  }

  link_if_present "eval_cal/v11_val_balanced.parquet" "/dev/shm/v11/data/v11_val_balanced.parquet"
  link_if_present "eval_cal/v11_ood_cal.parquet" "/dev/shm/v11/data/v11_ood_cal.parquet"
  link_if_present "eval_cal/amber_gold_val.parquet" "/dev/shm/v2_data/amber_gold/heldout/validation-00000.parquet"
  link_if_present "eval_cal/public_core_val.parquet" "/dev/shm/v2_data/public_core/released/validation-00000.parquet"
  link_if_present "eval_cal/routing_cal.parquet" "/dev/shm/routing_ablation/routing_cal.parquet"
  link_if_present "eval_cal/when2call_pref_val.parquet" "/workspace/testforge/data/flywheel_turn001_when2call/when2call_pref_val.parquet"
  link_if_present "eval_cal/nli_144_confirmation.parquet" "/workspace/testforge/data/flywheel_nli_6912_amber_logits/nli_144_confirmation.parquet"
  link_if_present "stage1/v19_stage1_820k_karpo_kd.parquet" "/dev/shm/v19_karpo/data/v19_stage1_820k_karpo_kd.parquet"
  link_if_present "stage2/v16_stage2_karpo_kd.parquet" "/dev/shm/v16_karpo/data/v16_stage2_karpo_kd.parquet"
  link_if_present "stage2/v20_stage2_karpo_kd.parquet" "/dev/shm/v20_karpo/data/v20_stage2_karpo_kd.parquet"
  link_if_present "stage2/v20_stage2_260k_karpo_kd.parquet" "/dev/shm/v20_karpo/data/v20_stage2_260k_karpo_kd.parquet"
  link_if_present "stage3_pending/v21_longctx_16k_32k_unscored.parquet" "/dev/shm/v21_karpo/data/v21_longctx_16k_32k_unscored.parquet"
  link_if_present "stage3_pending/v21_v10_novel_s2_unscored.parquet" "/dev/shm/v21_karpo/data/v21_v10_novel_s2_unscored.parquet"
}

# Optionally pull private Hugging Face Storage Bucket artifacts (e.g. ericlewis/tern-decisions-master-v20-bucket) into /dev/shm on boot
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
  verify_and_link_master_tree "${BUCKET_DEST}"
fi

# Optionally pull private Hugging Face dataset repo into /dev/shm on boot
if [ -n "${HF_DATASET_REPO:-}" ] && [ "${HF_DATASET_SYNC_ON_START:-1}" != "0" ]; then
  DATASET_DEST="${HF_DATASET_DEST:-/dev/shm/data/master}"
  mkdir -p "${DATASET_DEST}"
  DL_ARGS=(--repo-type dataset --local-dir "${DATASET_DEST}")
  if [ -n "${HF_DATASET_REVISION:-}" ]; then
    DL_ARGS+=(--revision "${HF_DATASET_REVISION}")
  fi

  if /venv/main/bin/hf download "${HF_DATASET_REPO}" "${DL_ARGS[@]}"; then
    verify_and_link_master_tree "${DATASET_DEST}"
  else
    echo "[testforge-onstart] WARN: dataset download failed for ${HF_DATASET_REPO}"
  fi
fi

# Optionally pull private/base HF model repos (space-separated) into /dev/shm/models/<name> on boot
if [ -n "${HF_MODEL_REPOS:-}" ] && [ "${HF_MODEL_SYNC_ON_START:-1}" != "0" ]; then
  for repo in ${HF_MODEL_REPOS}; do
    model_dest="/dev/shm/models/${repo##*/}"
    mkdir -p "${model_dest}"
    /venv/main/bin/hf download "${repo}" --repo-type model --local-dir "${model_dest}" \
      || echo "[testforge-onstart] WARN: model download failed for ${repo}"
  done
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
