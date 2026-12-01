#!/usr/bin/env bash
# Phase 5B (8x RTX PRO 6000 S): Herb-380M Turnkey 8-GPU Campaign (#432/#457, Target 52-54+ DI 0.3)
# - Direct HF Bucket <-> /dev/shm staging (ZERO testforge-hub relay)
# - GPUs 0..3: Full `typed_decisions_master_v1` (commercial_clean + research_kd) -> 380M super-teacher
# - GPUs 4..7: Strictly `commercial_clean` lineage -> Apache-2.0/MIT commercial flagship
# - Post-train souping (`soup_H380_full`, `soup_H380_comm`) + DI 0.3 fixed1k screening + full 8-GPU DI 0.3 eval
# - Direct Vast -> HF Bucket checkpoint sync + zero-idle `campaign.done` teardown sentinel
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/dev/shm/herb_380m_8gpu}"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
mkdir -p "$DATA_DIR/herb_380m_init" "$DATA_DIR/data_packs/typed_decisions_master_v1" \
         "$WORK_ROOT/eval_dir" "$SUITE_DIR" "$OUT_DIR"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export HF_HOME="${HF_HOME:-/dev/shm/work/hf_cache}"
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_NATIVE_JIT=1

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || true)"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

echo "[herb-380m] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
INIT_DIR="$DATA_DIR/herb_380m_init"
MANIFEST_PATH="$DATA_DIR/data_packs/typed_decisions_master_v1/manifest.json"
TRAINER="$REPO_DIR/scripts/train_herb_380m_8gpu.py"

echo "[herb-380m] Stage 0: Syncing herb_380m_init, typed_decisions_master_v1, and eval suites into /dev/shm..."
"$HF_BIN" buckets sync "$B/research/herb_380m_init" "$INIT_DIR"
"$HF_BIN" buckets sync "$B/data_packs/typed_decisions_master_v1" "$DATA_DIR/data_packs/typed_decisions_master_v1"
"$HF_BIN" buckets cp "$B/eval_harness/eval/fixed-1k.jsonl.gz" "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz"
"$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

# Sync all non-eval, firewall-cleared text shards referenced by manifest.json into /dev/shm
"$PY_BIN" - "$MANIFEST_PATH" "$DATA_DIR" "$B" "$HF_BIN" << 'PYEOF'
import json, subprocess, sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
bucket_uri = sys.argv[3].rstrip("/")
hf_bin = sys.argv[4]

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
seen = set()
for sh in manifest.get("shards", []):
    if sh.get("modality") != "text":
        continue
    if sh.get("role") == "eval_only" or sh.get("firewall_status") not in ("train_cleared", "PASS"):
        continue
    rel = str(sh.get("rel_path") or "").lstrip("/")
    if not rel or rel.startswith("hf://") or "hf:/" in rel or rel in seen:
        continue
    seen.add(rel)
    dst = data_dir / rel
    if dst.is_file() and dst.stat().st_size > 0:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([hf_bin, "buckets", "cp", f"{bucket_uri}/{rel}", str(dst)], check=True)
print(f"[herb-380m] Staged {len(seen)} text training shards into {data_dir}")
PYEOF

# Emit deterministic campaign plan manifest
"$PY_BIN" "$TRAINER" --plan-only --init-dir "$INIT_DIR" --manifest "$MANIFEST_PATH" --out-dir "$OUT_DIR"

ARMS=(
  "h380_full_lr20_p25_s1"
  "h380_full_lr15_p30_s2"
  "h380_full_lr25_f4_s3"
  "h380_full_highkd_s4"
  "h380_comm_lr20_p25_s5"
  "h380_comm_lr15_p35_s6"
  "h380_comm_lr25_f4_s7"
  "h380_comm_s2500_s8"
)

echo "[herb-380m] Stage 1: Launching 8 Parallel Phase 5B Arms at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
for gpu in "${!ARMS[@]}"; do
  arm="${ARMS[$gpu]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$TRAINER" \
    --arm "$arm" \
    --init-dir "$INIT_DIR" \
    --manifest "$MANIFEST_PATH" \
    --bucket-root "$DATA_DIR" \
    --out-dir "$OUT_DIR/$arm" \
    > "$OUT_DIR/${arm}.log" 2>&1 &
  PIDS+=($!)
done

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[herb-380m] WARNING: GPU $idx arm (${ARMS[$idx]}) exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[herb-380m] Stage 2: Souping Full & Commercial-Clean Families (soup_H380)..."
FULL_CKPTS=()
COMM_CKPTS=()
for arm in "${ARMS[@]:0:4}"; do
  [ -f "$OUT_DIR/$arm/model.safetensors" ] && FULL_CKPTS+=("$OUT_DIR/$arm")
done
for arm in "${ARMS[@]:4:4}"; do
  [ -f "$OUT_DIR/$arm/model.safetensors" ] && COMM_CKPTS+=("$OUT_DIR/$arm")
done

if [ "${#FULL_CKPTS[@]}" -ge 2 ]; then
  "$PY_BIN" "$TRAINER" --soup-dirs "${FULL_CKPTS[@]}" --soup-out "$OUT_DIR/soup_H380_full"
fi
if [ "${#COMM_CKPTS[@]}" -ge 2 ]; then
  "$PY_BIN" "$TRAINER" --soup-dirs "${COMM_CKPTS[@]}" --soup-out "$OUT_DIR/soup_H380_comm"
fi

echo "[herb-380m] Stage 3: Post-Train DI 0.3 Screening (fixed1k across arms + soups)..."
mkdir -p "$OUT_DIR/di1k"
CANDS=()
for d in "$OUT_DIR"/h380_* "$OUT_DIR"/soup_H380_*; do
  [ -f "$d/model.safetensors" ] && [ -f "$d/joint_head.safetensors" ] && CANDS+=("$d")
done

for i in "${!CANDS[@]}"; do
  gpu=$((i % 8))
  cdir="${CANDS[$i]}"
  tag="$(basename "$cdir")"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$cdir" --name "h380_f1k_${tag}" \
    --out-dir "$OUT_DIR/di1k/${tag}" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_DIR/di1k/${tag}.log" 2>&1 &
  if [ $(((i + 1) % 8)) -eq 0 ]; then wait; fi
done
wait

WINNER_INFO=$("$PY_BIN" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
(out / "herb_380m_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
if rows and rows[0]["di_fixed1k"] >= 48.0:
    print(rows[0]["dir"])
else:
    print("")
PYEOF
)

echo "[herb-380m] #1 Candidate clearing >= 48.0 fixed1k for Full 8-GPU DI 0.3: ${WINNER_INFO:-NONE_BELOW_48}"
if [ -n "$WINNER_INFO" ] && [ -d "$WINNER_INFO" ]; then
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WINNER_INFO" --name "herb_380m_winner_full_o1" \
    --out-dir "$OUT_DIR/di03_full_o1_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 4 --gpus 8 --no-wandb \
    --model-dir "$WINNER_INFO" --name "herb_380m_winner_full_o4" \
    --out-dir "$OUT_DIR/di03_full_o4_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
fi

echo "[herb-380m] Stage 4: Direct Vast -> HF Bucket checkpoint sync (excluding shards/*)..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/herb_380m_phase5b_campaign" \
  --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*"

if [ "$FAILS" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS" > "$WORK_ROOT/campaign.done"
fi
echo "[herb-380m] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
