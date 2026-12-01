#!/usr/bin/env bash
# Cluster M Phase-1 From-Scratch Pretraining (`MuonAdamWHybrid`) 8-GPU Launcher (`Pod 3`)
# - Direct HF Bucket <-> /dev/shm streaming (`pretrain_shards/v1/` -> `/dev/shm/from_scratch_phase1_cluster_m/`,
#   ZERO testforge-hub NAT relay, `/workspace` fallback if /dev/shm < 40 GiB, HF token preserved across HF_HOME)
# - Fail-closed `eval_firewall_receipt.json` gate (`verdict == "GO"`, `total_violations == 0`,
#   `six_gram_collisions == 0`, `karpo_kd_rows == 0`, `firewall_text_hash_count > 0`) BEFORE Step 1
# - Hardware-aware batch/accum/checkpointing defaults safe on BOTH `8x RTX 5090` (32 GiB) & `8x PRO 6000` (96 GiB)
# - Launches `torchrun --nproc_per_node=8 scripts/train_from_scratch_herb_8gpu.py` (`herb_150m` Phase 1 default)
# - Verifies scalar `rank_gate ()` + `zero_wd_violations == 0` + `fp8 >= 28 dB`, syncs to HF Bucket
#   (`research/from_scratch_phase1_cluster_m/`), and writes `campaign.done` sentinel.
set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHDYNAMO_DISABLE=1
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_XET_HIGH_PERFORMANCE=1
export NCCL_ASYNC_ERROR_HANDLING=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"

# Configurable flags / env overrides
TIER="${TIER:-herb_150m}"
OBJECTIVE="${OBJECTIVE:-joint_mlm_decision}"
OPTIMIZER_MODE="${OPTIMIZER_MODE:-muon_adamw_hybrid}"
TOKENIZER_DIR="${TOKENIZER_DIR:-ericlewis/herb-150m}"
DEVICE="${DEVICE:-auto}"
SEQ_LEN="${SEQ_LEN:-512}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
STEPS="${STEPS:-2000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SAVE_EVERY="${SAVE_EVERY:-500}"
MAX_VAL_ROWS="${MAX_VAL_ROWS:-512}"
SEED="${SEED:-20261201}"
INIT_BUNDLE="${INIT_BUNDLE:-}"
STAGE_LABEL="${STAGE_LABEL:-}"
MUON_WD="${MUON_WD:-0.05}"
ADAMW_WD="${ADAMW_WD:-0.05}"
SYS1_LOSS_WEIGHT="${SYS1_LOSS_WEIGHT:-1.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
WSD_SCHEDULE="${WSD_SCHEDULE:-wsd_1sqrt}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.05}"
USE_FLASH_ATTN="${USE_FLASH_ATTN:-auto}"
EXPORT_QUANTIZE="${EXPORT_QUANTIZE:-none}"
BF16="${BF16:-true}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
DRY_RUN="${DRY_RUN:-0}"
PLAN_ONLY="${PLAN_ONLY:-0}"
OFFLINE_SYNTHETIC="${OFFLINE_SYNTHETIC:-0}"
PRINT_CMD_ONLY="${PRINT_CMD_ONLY:-0}"
SKIP_BUCKET_SYNC="${SKIP_BUCKET_SYNC:-0}"
MIN_SHM_GB="${MIN_SHM_GB:-40}"
MAX_PIP_WAIT_ITERS="${MAX_PIP_WAIT_ITERS:-90}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --objective) OBJECTIVE="$2"; shift 2 ;;
    --optimizer-mode) OPTIMIZER_MODE="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --max-seq-len) MAX_SEQ_LEN="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --corpus-dir) CORPUS_DIR="$2"; shift 2 ;;
    --corpus-subpath) CORPUS_SUBPATH="$2"; shift 2 ;;
    --bucket-out-rel) BUCKET_OUT_REL="$2"; shift 2 ;;
    --init-bundle) INIT_BUNDLE="$2"; shift 2 ;;
    --stage-label) STAGE_LABEL="$2"; shift 2 ;;
    --nproc-per-node) NPROC_PER_NODE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --plan-only) PLAN_ONLY=1; shift ;;
    --offline-synthetic) OFFLINE_SYNTHETIC=1; shift ;;
    --print-cmd-only) PRINT_CMD_ONLY=1; shift ;;
    *) echo "[cluster-m] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$INIT_BUNDLE" ]; then
  STAGE_LABEL="${STAGE_LABEL:-stage2}"
  MUON_LR="${MUON_LR:-5e-4}"
  ADAMW_LR="${ADAMW_LR:-1.5e-4}"
  HEAD_LR="${HEAD_LR:-3e-4}"
  WARMUP_FRAC="${WARMUP_FRAC:-0.05}"
  STABLE_FRAC="${STABLE_FRAC:-0.55}"
else
  STAGE_LABEL="${STAGE_LABEL:-phase1}"
  MUON_LR="${MUON_LR:-1.5e-3}"
  ADAMW_LR="${ADAMW_LR:-3.0e-4}"
  HEAD_LR="${HEAD_LR:-6.0e-4}"
  WARMUP_FRAC="${WARMUP_FRAC:-0.03}"
  STABLE_FRAC="${STABLE_FRAC:-0.77}"
fi

# 1. Resolve WORK_ROOT (/dev/shm primary, /workspace fallback when < MIN_SHM_GB)
WORK_ROOT="${WORK_ROOT:-/dev/shm/from_scratch_phase1_cluster_m}"
if [ -n "${FORCE_SHM_AVAIL_GB:-}" ]; then
  SHM_AVAIL_GB="$FORCE_SHM_AVAIL_GB"
else
  SHM_AVAIL_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}' || echo "0")
fi
if [ "${SHM_AVAIL_GB:-0}" -lt "$MIN_SHM_GB" ] && [ "${WORK_ROOT}" = "/dev/shm/from_scratch_phase1_cluster_m" ]; then
  echo "[cluster-m] WARNING: /dev/shm has only ${SHM_AVAIL_GB}G (<${MIN_SHM_GB}G); falling back to /workspace/from_scratch_phase1_cluster_m"
  WORK_ROOT="${WORKSPACE_FALLBACK_ROOT:-/workspace/from_scratch_phase1_cluster_m}"
fi

CORPUS_DIR="${CORPUS_DIR:-$WORK_ROOT/pretrain_shards/v1}"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/out}"
LOG_DIR="$OUT_DIR/logs"
SENTINEL_FILE="${CAMPAIGN_DONE_PATH:-$WORK_ROOT/campaign.done}"
mkdir -p "$CORPUS_DIR" "$OUT_DIR" "$LOG_DIR"
if [ "$PRINT_CMD_ONLY" != "1" ]; then
  trap 'echo FAIL > "$SENTINEL_FILE"' ERR
fi

# 2. Preserve HF token BEFORE pointing HF_HOME into /dev/shm (or custom WORK_ROOT)
_SAFE_HOME="${HOME:-/root}"
if [ -z "${HF_TOKEN:-}" ]; then
  for tok_file in "$_SAFE_HOME/.cache/huggingface/token" "$_SAFE_HOME/.huggingface/token"; do
    if [ -s "$tok_file" ]; then
      HF_TOKEN="$(tr -d '[:space:]' < "$tok_file")"
      export HF_TOKEN
      break
    fi
  done
fi
if [ -z "${HF_TOKEN:-}" ] && [ -f "$_SAFE_HOME/.config/testforge/secrets.env" ]; then
  # shellcheck disable=SC1091
  set +u
  source "$_SAFE_HOME/.config/testforge/secrets.env"
  set -u
fi
export HF_HOME="${HF_HOME:-$WORK_ROOT/hf_cache}"
mkdir -p "$HF_HOME"
if [ -n "${HF_TOKEN:-}" ] && [ ! -s "$HF_HOME/token" ]; then
  (umask 077 && printf '%s\n' "$HF_TOKEN" > "$HF_HOME/token")
fi

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
if [ ! -x "$PY_BIN" ]; then
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    PY_BIN="$REPO_DIR/.venv/bin/python"
  else
    PY_BIN="$(command -v python3)"
  fi
fi
TORCHRUN_BIN="${TORCHRUN_BIN:-$(dirname "$PY_BIN")/torchrun}"
[ -x "$TORCHRUN_BIN" ] || TORCHRUN_BIN="$(command -v torchrun || true)"
HF_BIN="${HF_BIN:-$(dirname "$PY_BIN")/hf}"
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || true)"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

TRAINER="${TRAINER:-$REPO_DIR/scripts/train_from_scratch_herb_8gpu.py}"
B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
CORPUS_SUBPATH="${CORPUS_SUBPATH:-pretrain_shards/v1}"
BUCKET_OUT_SUBPATH="${BUCKET_OUT_REL:-${BUCKET_OUT_SUBPATH:-research/from_scratch_phase1_cluster_m}}"

if [ "$DRY_RUN" != "1" ] && [ "$PLAN_ONLY" != "1" ] && [ "$PRINT_CMD_ONLY" != "1" ]; then
  echo "[cluster-m] Waiting for pip bootstrap (if still running)..."
  for _i in $(seq 1 "$MAX_PIP_WAIT_ITERS"); do
    [ -f /tmp/pip_onstart.done ] && break
    sleep 2
  done
fi

# 3. Auto-detect min GPU VRAM (MiB) and scale batch inversely with SEQ_LEN/512
#    so both seq_len=512 (Phase 1) and seq_len=4096 (Stage 2) fit 32 GiB 5090 & 96 GiB PRO 6000 safely.
if [ -n "${FORCE_GPU_VRAM_MIB:-}" ]; then
  MIN_VRAM_MIB="$FORCE_GPU_VRAM_MIB"
elif command -v nvidia-smi >/dev/null 2>&1; then
  MIN_VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -n1 | tr -d '[:space:]' || echo "0")
else
  MIN_VRAM_MIB=0
fi
[ -n "$MIN_VRAM_MIB" ] || MIN_VRAM_MIB=0

case "$TIER" in
  herb_50m_proxy)
    BASE_MB_512=32
    BASE_GA_512=4
    DEFAULT_CKPT="false"
    ;;
  herb_150m)
    if [ "$MIN_VRAM_MIB" -ge 49152 ]; then
      BASE_MB_512=32
      BASE_GA_512=4
      DEFAULT_CKPT="false"
    else
      BASE_MB_512=16
      BASE_GA_512=8
      DEFAULT_CKPT="false"
    fi
    ;;
  herb_380m)
    if [ "$MIN_VRAM_MIB" -ge 81920 ]; then
      BASE_MB_512=16
      BASE_GA_512=8
      DEFAULT_CKPT="false"
    elif [ "$MIN_VRAM_MIB" -ge 49152 ]; then
      BASE_MB_512=16
      BASE_GA_512=8
      DEFAULT_CKPT="true"
    else
      BASE_MB_512=8
      BASE_GA_512=16
      DEFAULT_CKPT="true"
    fi
    ;;
  herb_500m)
    BASE_MB_512=8
    BASE_GA_512=16
    if [ "$MIN_VRAM_MIB" -lt 81920 ]; then
      BASE_MB_512=4
      BASE_GA_512=32
    fi
    DEFAULT_CKPT="true"
    ;;
  *)
    echo "[cluster-m] Unsupported TIER=$TIER" >&2
    exit 2
    ;;
esac

SEQ_SCALE=$(( SEQ_LEN / 512 ))
[ "$SEQ_SCALE" -ge 1 ] || SEQ_SCALE=1
DEFAULT_MB=$(( BASE_MB_512 / SEQ_SCALE ))
[ "$DEFAULT_MB" -ge 1 ] || DEFAULT_MB=1
TARGET_MB_GA=$(( BASE_MB_512 * BASE_GA_512 ))
DENOM=$(( DEFAULT_MB * SEQ_SCALE ))
DEFAULT_GA=$(( (TARGET_MB_GA + DENOM - 1) / DENOM ))
[ "$DEFAULT_GA" -ge 1 ] || DEFAULT_GA=1

MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-$DEFAULT_MB}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-$DEFAULT_GA}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-$DEFAULT_CKPT}"
if [ -z "${SYS1_MICRO_BATCH_SIZE:-}" ] && [ "$SEQ_LEN" -ge 4096 ]; then
  SYS1_MICRO_BATCH_SIZE="$MICRO_BATCH_SIZE"
fi

# 4. Stage corpus + optional HF Bucket --init-bundle directly into /dev/shm (ZERO hub relay)
FIREWALL_RECEIPT="$CORPUS_DIR/eval_firewall_receipt.json"
if [ "$DRY_RUN" != "1" ] && [ "$OFFLINE_SYNTHETIC" != "1" ] && [ "$PRINT_CMD_ONLY" != "1" ] && [ "$PLAN_ONLY" != "1" ]; then
  if [ ! -f "$CORPUS_DIR/manifest.json" ] || [ ! -f "$FIREWALL_RECEIPT" ]; then
    echo "[cluster-m] Staging $B/$CORPUS_SUBPATH -> $CORPUS_DIR ..."
    [ -n "$HF_BIN" ] || { echo "FATAL: hf CLI missing and $CORPUS_DIR not pre-staged" >&2; exit 1; }
    "$HF_BIN" buckets sync "$B/$CORPUS_SUBPATH" "$CORPUS_DIR"
  fi
  if [ -n "$INIT_BUNDLE" ] && [[ "$INIT_BUNDLE" == hf://* ]]; then
    LOCAL_INIT_BUNDLE="$WORK_ROOT/init_bundle"
    mkdir -p "$LOCAL_INIT_BUNDLE"
    echo "[cluster-m] Staging init-bundle $INIT_BUNDLE -> $LOCAL_INIT_BUNDLE ..."
    [ -n "$HF_BIN" ] || { echo "FATAL: hf CLI missing for init-bundle sync" >&2; exit 1; }
    "$HF_BIN" buckets sync "$INIT_BUNDLE" "$LOCAL_INIT_BUNDLE"
    INIT_BUNDLE="$LOCAL_INIT_BUNDLE"
  fi
fi

# 5. Fail-closed eval_firewall_receipt.json gate BEFORE Step 1
if [ "$DRY_RUN" != "1" ] && [ "$OFFLINE_SYNTHETIC" != "1" ] && [ "$PRINT_CMD_ONLY" != "1" ]; then
  if [ "$PLAN_ONLY" != "1" ] || [ -f "$FIREWALL_RECEIPT" ]; then
    "$PY_BIN" - "$CORPUS_DIR" "$FIREWALL_RECEIPT" << 'PYEOF'
import json, sys
from pathlib import Path

corpus_dir = Path(sys.argv[1])
rp = Path(sys.argv[2])
manifest_path = corpus_dir / "manifest.json"
if not rp.is_file() and manifest_path.is_file():
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    fw = (m.get("files") or {}).get("eval_firewall_receipt")
    if isinstance(fw, dict) and isinstance(fw.get("path"), str):
        cand = Path(fw["path"])
        rp = cand if cand.is_file() else (corpus_dir / cand.name)

if not rp.is_file():
    raise SystemExit(f"FATAL: missing {rp} — refusing Cluster M launch without eval_firewall_v1 GO receipt")

d = json.loads(rp.read_text(encoding="utf-8"))
v = int(d.get("total_violations", -1))
sg = int(d.get("six_gram_collisions", -1))
kd = int(d.get("karpo_kd_rows", -1))
verdict = str(d.get("verdict", "")).upper()
fw_hashes = int(d.get("firewall_text_hash_count", 0))

if verdict != "GO" or v != 0 or sg != 0 or kd != 0 or fw_hashes <= 0:
    raise SystemExit(
        f"FATAL: eval_firewall_receipt gate failed ({rp}): "
        f"verdict={verdict!r} violations={v} six_gram={sg} karpo_kd={kd} text_hashes={fw_hashes}"
    )
print(
    f"[cluster-m] Fail-closed firewall gate PASS ({rp}): "
    f"verdict={verdict} violations={v} six_gram={sg} karpo_kd={kd} text_hashes={fw_hashes}"
)
PYEOF
  fi
fi

# 6. Assemble exact locked CLI arguments for scripts/train_from_scratch_herb_8gpu.py
CMD_ARGS=(
  "$TRAINER"
  --tier "$TIER"
  --objective "$OBJECTIVE"
  --optimizer-mode "$OPTIMIZER_MODE"
  --out-dir "$OUT_DIR"
  --out-json "$OUT_DIR/from_scratch_phase1_report.json"
  --tokenizer-dir "$TOKENIZER_DIR"
  --device "$DEVICE"
  --seq-len "$SEQ_LEN"
  --max-seq-len "$MAX_SEQ_LEN"
  --steps "$STEPS"
  --micro-batch-size "$MICRO_BATCH_SIZE"
  --grad-accum-steps "$GRAD_ACCUM_STEPS"
  --eval-every "$EVAL_EVERY"
  --save-every "$SAVE_EVERY"
  --max-val-rows "$MAX_VAL_ROWS"
  --seed "$SEED"
  --muon-lr "$MUON_LR"
  --adamw-lr "$ADAMW_LR"
  --head-lr "$HEAD_LR"
  --muon-weight-decay "$MUON_WD"
  --adamw-weight-decay "$ADAMW_WD"
  --sys1-loss-weight "$SYS1_LOSS_WEIGHT"
  --max-grad-norm "$MAX_GRAD_NORM"
  --wsd-schedule "$WSD_SCHEDULE"
  --warmup-frac "$WARMUP_FRAC"
  --stable-frac "$STABLE_FRAC"
  --min-lr-ratio "$MIN_LR_RATIO"
  --use-flash-attn "$USE_FLASH_ATTN"
  --export-quantize "$EXPORT_QUANTIZE"
  --stage-label "$STAGE_LABEL"
)

if [ -n "$INIT_BUNDLE" ]; then
  CMD_ARGS+=(--init-bundle "$INIT_BUNDLE")
fi
if [ -n "${SYS1_MICRO_BATCH_SIZE:-}" ]; then
  CMD_ARGS+=(--sys1-micro-batch-size "$SYS1_MICRO_BATCH_SIZE")
fi
if [ "$BF16" = "true" ] || [ "$BF16" = "1" ]; then
  CMD_ARGS+=(--bf16)
else
  CMD_ARGS+=(--no-bf16)
fi
if [ "$GRADIENT_CHECKPOINTING" = "true" ] || [ "$GRADIENT_CHECKPOINTING" = "1" ]; then
  CMD_ARGS+=(--gradient-checkpointing)
else
  CMD_ARGS+=(--no-gradient-checkpointing)
fi
if [ "$OFFLINE_SYNTHETIC" = "1" ]; then
  CMD_ARGS+=(--offline-synthetic)
elif [ -f "$CORPUS_DIR/manifest.json" ] && [ -f "$FIREWALL_RECEIPT" ]; then
  CMD_ARGS+=(--corpus-dir "$CORPUS_DIR" --firewall-receipt "$FIREWALL_RECEIPT")
elif [ "$DRY_RUN" != "1" ] && [ "$PLAN_ONLY" != "1" ] && [ "$PRINT_CMD_ONLY" != "1" ]; then
  CMD_ARGS+=(--corpus-dir "$CORPUS_DIR" --firewall-receipt "$FIREWALL_RECEIPT")
fi
if [ "$DRY_RUN" = "1" ]; then
  CMD_ARGS+=(--dry-run)
fi
if [ "$PLAN_ONLY" = "1" ]; then
  CMD_ARGS+=(--plan-only)
fi

if [ "$DRY_RUN" = "1" ] || [ "$PLAN_ONLY" = "1" ]; then
  if [ "$NPROC_PER_NODE" = "8" ] && [ "${FORCE_8GPU_DRY_RUN:-0}" != "1" ]; then
    NPROC_PER_NODE=1
  fi
fi

if [ "$NPROC_PER_NODE" -gt 1 ] 2>/dev/null; then
  [ -n "$TORCHRUN_BIN" ] || { echo "FATAL: torchrun missing for NPROC_PER_NODE=$NPROC_PER_NODE" >&2; exit 1; }
  LAUNCH_CMD=("$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" "${CMD_ARGS[@]}")
else
  LAUNCH_CMD=("$PY_BIN" "${CMD_ARGS[@]}")
fi

echo "[cluster-m] WORK_ROOT=$WORK_ROOT TIER=$TIER OBJECTIVE=$OBJECTIVE VRAM_MIB=$MIN_VRAM_MIB MB=$MICRO_BATCH_SIZE GA=$GRAD_ACCUM_STEPS CKPT=$GRADIENT_CHECKPOINTING NPROC=$NPROC_PER_NODE"
if [ "$PRINT_CMD_ONLY" = "1" ]; then
  printf '%q ' "${LAUNCH_CMD[@]}"
  printf '\n'
  exit 0
fi

# 7. Execute Cluster M Phase-1 training
"${LAUNCH_CMD[@]}" 2>&1 | tee "$LOG_DIR/train_phase1.log"

# 8. Post-run integrity verification (report gates + 0-D scalar rank_gate [])
if [ "$PLAN_ONLY" != "1" ]; then
  "$PY_BIN" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rep_path = out_dir / "from_scratch_phase1_report.json"
if not rep_path.is_file():
    raise SystemExit(f"FATAL: missing training report {rep_path}")
rep = json.loads(rep_path.read_text(encoding="utf-8"))
zwd = int(rep.get("zero_wd_violations", -1))
nans = int(rep.get("nan_inf_count", -1))
rg_shape = rep.get("rank_gate_shape", None)
fp8_ok = bool((rep.get("fp8_quant_snr") or {}).get("passes_28db_gate", False))
if zwd != 0 or nans != 0 or rg_shape != [] or not fp8_ok:
    raise SystemExit(
        f"FATAL: post-run integrity gate failed: zero_wd={zwd} nan_inf={nans} "
        f"rank_gate_shape={rg_shape} fp8_ok={fp8_ok}"
    )

jh = out_dir / "bundle" / "joint_head.safetensors"
if jh.is_file():
    from safetensors import safe_open
    with safe_open(str(jh), framework="pt") as f:
        if "rank_gate" not in f.keys():
            raise SystemExit(f"FATAL: missing rank_gate in {jh}")
        if tuple(f.get_tensor("rank_gate").shape) != ():
            raise SystemExit(f"FATAL: rank_gate in {jh} is not 0-D scalar ()")

print(
    f"[cluster-m] Post-run integrity PASS: zero_wd={zwd} nan_inf={nans} "
    f"rank_gate_shape={rg_shape} fp8_ok={fp8_ok}"
)
PYEOF
fi

# 9. Direct HF Bucket sync (research/from_scratch_phase1_cluster_m/) + campaign.done
if [ "$DRY_RUN" != "1" ] && [ "$PLAN_ONLY" != "1" ] && [ "$SKIP_BUCKET_SYNC" != "1" ]; then
  echo "[cluster-m] Syncing $OUT_DIR -> $B/$BUCKET_OUT_SUBPATH ..."
  [ -n "$HF_BIN" ] || { echo "FATAL: hf CLI missing for bucket sync" >&2; exit 1; }
  "$HF_BIN" buckets sync "$OUT_DIR" "$B/$BUCKET_OUT_SUBPATH"
fi

echo "OK" > "$SENTINEL_FILE"
echo "[cluster-m] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
