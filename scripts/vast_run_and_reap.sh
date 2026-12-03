#!/usr/bin/env bash
# Zero-idle-waste Vast.ai orchestrator:
#   1. Provisions (dry-run by default; pass --execute to launch & auto-reap) via guarded vast_fleet.py
#   2. Waits for SSH + onstart bootstrap (/tmp/pip_onstart.done)
#   3. Hydrates fast_cache/*.tar.zst + optional HF models directly HF <-> Vast /dev/shm (ZERO hub relay)
#   4. Streams clean tracked code from origin/<git-ref> (excludes paper/ unless --include-paper)
#   5. Runs the remote workload, syncs --out-dir directly Vast -> HF Bucket, and destroys the Vast
#      instance automatically in an EXIT trap so zero paid minutes are wasted.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-${REPO_ROOT}/.venv/bin/python}"
[ -x "${PY_BIN}" ] || PY_BIN="$(command -v python3)"
SSH_KEY="${VAST_SSH_KEY:-$HOME/.ssh/id_ed25519}"

OFFER_ID=""
AUTO_PICK=0
GPU_NAME="RTX_PRO_6000_S"
NUM_GPUS=8
MAX_DPH="18.0"
DISK_GB=250
LABEL="vast-run"
IMAGE="${HERB_TRAIN_IMAGE:-vastai/pytorch:2.14.1-cu132-cuda-13.2-mini-py312-2026-11-20}"
GIT_REF="main"
HF_BUCKET="${HF_BUCKET:-ericlewis/tern-decisions-master-v20-bucket}"
FAST_CACHE=""
SUBPATHS=""
MODELS=""
REMOTE_CMD=""
OUT_DIR=""
OUT_BUCKET_SUBPATH=""
EXECUTE=0
KEEP_ON_FAIL=0

usage() {
  cat <<'EOF'
Usage: scripts/vast_run_and_reap.sh [options]

Required:
  --offer-id ID | --auto-pick     Target Vast offer ID (or --auto-pick with --gpu/--num-gpus)
  --remote-cmd CMD                Bash command to execute on the Vast node inside /workspace/testforge

Options:
  --gpu NAME                      GPU name for --auto-pick (default: RTX_PRO_6000_S)
  --num-gpus N                    GPU count for --auto-pick (default: 8)
  --max-dph FLOAT                 Hourly guardrail cap in USD (default: 18.0)
  --disk GB                       Root disk size in GB (default: 250)
  --label LABEL                   Vast instance label (default: vast-run)
  --image IMAGE                   Docker image (default: public vastai/pytorch cu132 base or $HERB_TRAIN_IMAGE)
  --git-ref REF                   Git ref to stream via git archive (default: main)
  --hf-bucket BUCKET              HF Storage Bucket (default: ericlewis/tern-decisions-master-v20-bucket)
  --fast-cache LIST               Comma-separated fast_cache/*.tar.zst names to extract into /dev/shm/bucket
  --subpaths LIST                 Comma-separated bucket subpaths to hf buckets sync into /dev/shm/bucket
  --models LIST                   Comma-separated HF model repos to download into /dev/shm/models/<name>
  --out-dir DIR                   Remote output directory on Vast to sync back to HF Bucket before reap
  --out-bucket-subpath SUBPATH    Destination subpath under HF_BUCKET for --out-dir
  --keep-on-fail                  Do not destroy instance if remote command fails (still prints SSH)
  --execute                       Execute real launch + run + auto-reap (dry-run by default)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --offer-id) OFFER_ID="$2"; shift 2 ;;
    --auto-pick) AUTO_PICK=1; shift ;;
    --gpu) GPU_NAME="$2"; shift 2 ;;
    --num-gpus) NUM_GPUS="$2"; shift 2 ;;
    --max-dph) MAX_DPH="$2"; shift 2 ;;
    --disk) DISK_GB="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --git-ref) GIT_REF="$2"; shift 2 ;;
    --hf-bucket) HF_BUCKET="$2"; shift 2 ;;
    --fast-cache) FAST_CACHE="$2"; shift 2 ;;
    --subpaths) SUBPATHS="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --remote-cmd) REMOTE_CMD="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --out-bucket-subpath) OUT_BUCKET_SUBPATH="$2"; shift 2 ;;
    --keep-on-fail) KEEP_ON_FAIL=1; shift ;;
    --execute) EXECUTE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "${REMOTE_CMD}" ]; then
  echo "ERROR: --remote-cmd is required." >&2
  exit 2
fi
if [ "${AUTO_PICK}" = "0" ] && [ -z "${OFFER_ID}" ]; then
  echo "ERROR: specify --offer-id ID or --auto-pick." >&2
  exit 2
fi

ONSTART_CMD="set -euo pipefail; exec > /var/log/testforge-onstart.log 2>&1; mkdir -p /workspace/testforge /dev/shm/data /dev/shm/models /dev/shm/logs /dev/shm/tmp /dev/shm/bucket/data_packs /dev/shm/bucket/eval_harness /dev/shm/work/hf_cache /tmp/triton_cache && ln -sfn /dev/shm/bucket /root/bucket && ln -sfn /dev/shm/bucket/data_packs /dev/shm/data_packs && ln -sfn /dev/shm/bucket/eval_harness /dev/shm/eval_harness && if [ ! -f /tmp/pip_onstart.done ]; then apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl jq tmux rsync zstd libsndfile1 >/dev/null && (command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh) && uv pip install --python /venv/main/bin/python --no-cache 'transformers==5.24.1' 'accelerate>=1.16.0' 'huggingface_hub>=2.5.0' 'hf_xet>=1.8.0' 'av>=14.0.0' 'soundfile>=0.14.0' 'pillow>=13.0.0' 'pyarrow>=23.0.0' 'safetensors>=0.8.0' 'datasets>=4.3.0' 'scipy>=1.18.0' 'scikit-learn>=1.7.0' sentencepiece protobuf 'httpx>=0.28.0' pytest && touch /tmp/pip_onstart.done; fi && echo TESTFORGE_NODE_READY"

LAUNCH_ARGS=(
  "${PY_BIN}" "${REPO_ROOT}/scripts/vast_fleet.py" launch
  --disk "${DISK_GB}"
  --max-dph "${MAX_DPH}"
  --label "${LABEL}"
  --image "${IMAGE}"
  --hf-bucket ""
  --git-repo ""
  --git-ref "${GIT_REF}"
  --onstart-cmd "${ONSTART_CMD}"
)
if [ "${AUTO_PICK}" = "1" ]; then
  LAUNCH_ARGS+=(--auto-pick --gpu "${GPU_NAME}" --num-gpus "${NUM_GPUS}")
else
  LAUNCH_ARGS+=(--offer-id "${OFFER_ID}")
fi

if [ "${EXECUTE}" = "0" ]; then
  "${LAUNCH_ARGS[@]}"
  echo "[vast-run] Dry-run plan:"
  echo "  fast_cache=${FAST_CACHE:-<none>} subpaths=${SUBPATHS:-<none>} models=${MODELS:-<none>}"
  echo "  out_dir=${OUT_DIR:-<none>} -> ${HF_BUCKET}/${OUT_BUCKET_SUBPATH:-<none>}"
  echo "  remote_cmd=${REMOTE_CMD}"
  echo "[vast-run] Re-run with --execute to provision, run, sync, and auto-reap."
  exit 0
fi

LAUNCH_JSON="$("${LAUNCH_ARGS[@]}" --execute)"
INSTANCE_ID="$("${PY_BIN}" -c 'import json,sys; d=json.loads(sys.stdin.read()); print((d.get("result") or {}).get("new_contract") or "")' <<<"${LAUNCH_JSON}")"
if [ -z "${INSTANCE_ID}" ]; then
  echo "ERROR: failed to resolve new_contract from launch response." >&2
  exit 1
fi
echo "[vast-run] Provisioned instance_id=${INSTANCE_ID}"

JOB_OK=0
cleanup() {
  local rc=$?
  set +e
  if [ "${JOB_OK}" = "0" ] && [ "${KEEP_ON_FAIL}" = "1" ]; then
    echo "[vast-run] WARN: job failed (rc=${rc}) and --keep-on-fail set; NOT destroying instance ${INSTANCE_ID}." >&2
    exit "${rc}"
  fi
  echo "[vast-run] Reaping Vast instance ${INSTANCE_ID}..."
  "${PY_BIN}" "${REPO_ROOT}/scripts/vast_fleet.py" destroy "${INSTANCE_ID}" --execute >/dev/null 2>&1 \
    && echo "[vast-run] Reaped instance ${INSTANCE_ID} ($0.00/hr)." \
    || echo "[vast-run] ERROR: failed to destroy ${INSTANCE_ID}; destroy manually!" >&2
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# Wait up to 360s for running + SSH reachable
SSH_HOST=""
SSH_PORT=""
for _i in $(seq 1 72); do
  INFO="$("${PY_BIN}" -c "import json; from testforge.box.vast_fleet import run_vastai_json; r=run_vastai_json(['show','instance','${INSTANCE_ID}']); d=r[0] if isinstance(r,list) else r; print(d.get('actual_status') or '', d.get('ssh_host') or '', d.get('ssh_port') or '')" 2>/dev/null || true)"
  STATUS="$(awk '{print $1}' <<<"${INFO}")"
  SSH_HOST="$(awk '{print $2}' <<<"${INFO}")"
  SSH_PORT="$(awk '{print $3}' <<<"${INFO}")"
  if [ "${STATUS}" = "running" ] && [ -n "${SSH_HOST}" ] && [ -n "${SSH_PORT}" ]; then
    if ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5 -p "${SSH_PORT}" "root@${SSH_HOST}" 'echo SSH_READY' >/dev/null 2>&1; then
      break
    fi
  fi
  sleep 5
done

echo "[vast-run] SSH ready: root@${SSH_HOST}:${SSH_PORT}; waiting for /tmp/pip_onstart.done + seeding HF auth..."
ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -p "${SSH_PORT}" "root@${SSH_HOST}" '
  set -euo pipefail
  for _i in $(seq 1 90); do
    [ -f /tmp/pip_onstart.done ] && break
    sleep 2
  done
  [ -f /tmp/pip_onstart.done ] || { tail -n 40 /var/log/testforge-onstart.log; exit 1; }
  if [ -r /proc/1/environ ]; then
    HF_LINE=$(tr "\0" "\n" < /proc/1/environ | grep -m1 "^HF_TOKEN=" || true)
    if [ -n "${HF_LINE}" ]; then
      mkdir -p /root/.cache/huggingface /dev/shm/work/hf_cache
      printf "%s" "${HF_LINE#HF_TOKEN=}" > /root/.cache/huggingface/token
      printf "%s" "${HF_LINE#HF_TOKEN=}" > /dev/shm/work/hf_cache/token
      chmod 600 /root/.cache/huggingface/token /dev/shm/work/hf_cache/token
      unset HF_LINE
    fi
  fi
'

echo "[vast-run] Streaming clean code (${GIT_REF}) -> /workspace/testforge..."
git -C "${REPO_ROOT}" archive --format=tar.gz "${GIT_REF}" -- src scripts configs pyproject.toml README.md workflows | \
  ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -p "${SSH_PORT}" "root@${SSH_HOST}" \
    'mkdir -p /workspace/testforge && tar -xzf - -C /workspace/testforge && uv pip install --python /venv/main/bin/python --no-cache --no-deps -e /workspace/testforge'

echo "[vast-run] Hydrating /dev/shm directly from HF..."
ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -p "${SSH_PORT}" "root@${SSH_HOST}" \
  "HF_BUCKET='${HF_BUCKET}' FAST_CACHE='${FAST_CACHE}' SUBPATHS='${SUBPATHS}' MODELS='${MODELS}' bash -s" <<'EOSYNC'
set -euo pipefail
export HF_HOME=/dev/shm/work/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
HF_BIN=/venv/main/bin/hf
B="hf://buckets/${HF_BUCKET#hf://buckets/}"
B="${B%/}"
mkdir -p /dev/shm/bucket /dev/shm/tmp /dev/shm/models

if [ -n "${FAST_CACHE}" ]; then
  for arch in $(printf '%s' "${FAST_CACHE}" | tr ',' ' '); do
    arch="${arch##*/}"
    "${HF_BIN}" buckets cp "${B}/fast_cache/${arch}" "/dev/shm/tmp/${arch}"
    zstd -dc "/dev/shm/tmp/${arch}" | tar -xf - -C /dev/shm/bucket
    rm -f "/dev/shm/tmp/${arch}"
  done
fi
if [ -n "${SUBPATHS}" ]; then
  for sub in $(printf '%s' "${SUBPATHS}" | tr ',' ' '); do
    sub="${sub#/}"
    mkdir -p "/dev/shm/bucket/${sub}"
    "${HF_BIN}" buckets sync --ignore-existing "${B}/${sub}" "/dev/shm/bucket/${sub}"
  done
fi
if [ -n "${MODELS}" ]; then
  for m in $(printf '%s' "${MODELS}" | tr ',' ' '); do
    mkdir -p "/dev/shm/models/${m##*/}"
    "${HF_BIN}" download "${m}" --repo-type model --local-dir "/dev/shm/models/${m##*/}"
  done
fi
EOSYNC

echo "[vast-run] Executing remote workload..."
ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -p "${SSH_PORT}" "root@${SSH_HOST}" \
  "cd /workspace/testforge && export HF_HOME=/dev/shm/work/hf_cache HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/testforge/src && ${REMOTE_CMD}"

if [ -n "${OUT_DIR}" ] && [ -n "${OUT_BUCKET_SUBPATH}" ]; then
  echo "[vast-run] Syncing ${OUT_DIR} -> ${HF_BUCKET}/${OUT_BUCKET_SUBPATH}..."
  ssh -i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -p "${SSH_PORT}" "root@${SSH_HOST}" \
    "export HF_HOME=/dev/shm/work/hf_cache HF_XET_HIGH_PERFORMANCE=1 && /venv/main/bin/hf buckets sync '${OUT_DIR}' 'hf://buckets/${HF_BUCKET#hf://buckets/}/${OUT_BUCKET_SUBPATH#/}' --exclude 'shards/*' --exclude '*/shards/*' --exclude '*/ckpt_step_*/*'"
fi

JOB_OK=1
echo "[vast-run] Run & direct HF sync completed; cleanup trap will destroy instance ${INSTANCE_ID}."
