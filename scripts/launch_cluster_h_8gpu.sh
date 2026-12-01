#!/usr/bin/env bash
# Track 1 Option 1 (<= $250 Cap): Cluster H Clean-Slate Unified Dataset Campaign (8x RTX PRO 6000 S)
# - Direct HF Bucket <-> /dev/shm staging (ZERO testforge-hub NAT relay)
# - Stage 0: Build/verify 0.00%-collision 400k Two-Tier Hierarchical clean-slate pack (`cluster_h_clean_slate_v1.parquet`)
#            in /dev/shm (or sync pre-built audited pack from HF Bucket) and assert `eval_firewall_v1` violations == 0!
# - Stage 1 (Phase A - Herb-380M Clean-Slate Unified, Target 50-54+ DI 0.3):
#            8 parallel 380M arms (256k-384k rows/arm, dynamic token-budget microbatching, WSD/cosine, zero-WD audited)
#            -> top-3 soup + di_fixed1k screening -> Gate >= 48.0 -> Official 140k DI 0.3 (o1 + o4) -> HF Bucket sync
# - Stage 2 (Phase B - Herb-150M Clean-Slate + Phase 5C 380M->150M Super-Teacher KD, Target 44-46+ DI 0.3):
#            Runs on the SAME warm cluster from Phase A's #1 380M winner + clean 150M base -> grade_v115 + di_fixed1k
#            -> Official 140k DI 0.3 (o1 + o4) -> HF Bucket sync
# - Stage 3: Zero-idle `campaign.done` sentinel for immediate `--execute` Vast destroy to $0.00/hr!
set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export HF_HOME="${HF_HOME:-/dev/shm/work/hf_cache}"
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_NATIVE_JIT=1

WORK_ROOT="${WORK_ROOT:-/dev/shm/cluster_h_8gpu}"
SHM_AVAIL_GB=$(df -BG /dev/shm | awk 'NR==2{gsub("G","",$4); print $4}')
if [ "${SHM_AVAIL_GB:-0}" -lt 40 ]; then
  echo "[cluster-h] WARNING: /dev/shm has only ${SHM_AVAIL_GB}G (<40G); falling back to /workspace/cluster_h_8gpu"
  WORK_ROOT="/workspace/cluster_h_8gpu"
fi
echo "[cluster-h] Using WORK_ROOT=$WORK_ROOT (/dev/shm avail=${SHM_AVAIL_GB}G, hard cap <= \$250)"
DATA_DIR="$WORK_ROOT/data"
PACK_DIR="$WORK_ROOT/clean_slate_pack"
OUT_A="$WORK_ROOT/out/phase_a_380m"
OUT_B="$WORK_ROOT/out/phase_b_150m"
SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
mkdir -p "$DATA_DIR/herb_380m_init" "$DATA_DIR/base_150m" "$DATA_DIR/eval_harness" \
         "$DATA_DIR/data_packs/typed_decisions_master_v1" "$PACK_DIR" \
         "$WORK_ROOT/eval_dir" "$SUITE_DIR" "$OUT_A" "$OUT_B"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || true)"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

echo "[cluster-h] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
INIT_380M="$DATA_DIR/herb_380m_init"
BASE_150M="$DATA_DIR/base_150m"
PACK_MANIFEST="$PACK_DIR/manifest.json"
FIREWALL_JSON="$DATA_DIR/eval_harness/eval_firewall_v1.json"
PHASE_A_TRAINER="$REPO_DIR/scripts/train_herb_380m_8gpu.py"
PHASE_B_TRAINER="$REPO_DIR/scripts/train_herb_150m_from_380m_kd.py"
PACK_BUILDER="$REPO_DIR/scripts/build_cluster_h_clean_slate_pack.py"
CH_CONFIG="$REPO_DIR/configs/cluster_h_clean_slate_manifest_v1.json"

echo "[cluster-h] Stage 0: Staging models, eval suites, and 0.00%-collision clean-slate pack into /dev/shm..."
[ -f "$INIT_380M/model.safetensors" ] || "$HF_BIN" buckets sync "$B/research/herb_380m_init" "$INIT_380M"
[ -f "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval/fixed-1k.jsonl.gz" "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz"
[ -f "$FIREWALL_JSON" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval_firewall_v1.json" "$FIREWALL_JSON"
[ -d "$SUITE_DIR/eval" ] || "$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

# Prefer pre-built audited Cluster H pack from HF Bucket if uploaded; otherwise stage ONLY required shards & build in /dev/shm!
if [ ! -f "$PACK_MANIFEST" ]; then
  if "$HF_BIN" buckets sync "$B/data_packs/cluster_h_clean_slate_v1" "$PACK_DIR" 2>/dev/null && [ -f "$PACK_MANIFEST" ]; then
    echo "[cluster-h] Synced pre-built audited Cluster H clean-slate pack from HF Bucket."
  else
    echo "[cluster-h] Staging required shards from configs/cluster_h_clean_slate_manifest_v1.json & building 400k pack in /dev/shm..."
    "$HF_BIN" buckets sync "$B/data_packs/typed_decisions_master_v1" "$DATA_DIR/data_packs/typed_decisions_master_v1"
    "$PY_BIN" - "$CH_CONFIG" "$DATA_DIR" "$B" "$HF_BIN" << 'PYEOF'
import json, subprocess, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
bucket_uri = sys.argv[3].rstrip("/")
hf_bin = sys.argv[4]

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
seen = set()
for item in cfg.get("shards", cfg.get("selected_shards", [])):
    rel = str(item.get("rel_path") or "").lstrip("/")
    if not rel or rel.startswith("hf://") or "hf:/" in rel or rel in seen:
        continue
    seen.add(rel)
    dst = data_dir / rel
    if dst.is_file() and dst.stat().st_size > 0:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([hf_bin, "buckets", "cp", f"{bucket_uri}/{rel}", str(dst)], check=True)
print(f"[cluster-h] Staged {len(seen)} required clean-slate source shards into {data_dir}")
PYEOF
    "$PY_BIN" "$PACK_BUILDER" \
      --bucket-root "$DATA_DIR" \
      --firewall "$FIREWALL_JSON" \
      --total-rows "${CLUSTER_H_TOTAL_ROWS:-400000}" \
      --out-dir "$PACK_DIR"
  fi
fi

# Hard Launch Gate: Assert 0 eval_firewall_v1 collisions in pack receipt before training a single step!
"$PY_BIN" - "$PACK_DIR/eval_firewall_receipt.json" << 'PYEOF'
import json, sys
from pathlib import Path
rp = Path(sys.argv[1])
if not rp.is_file():
    raise SystemExit(f"FATAL: missing {rp} — refusing to train without eval_firewall_v1 0-collision receipt!")
d = json.loads(rp.read_text(encoding="utf-8"))
v = int(d.get("total_violations", d.get("violations", d.get("post_filter_violations", -1))))
verdict = str(d.get("verdict", "GO" if v == 0 else "NO-GO")).upper()
fw_hashes = int(d.get("firewall_text_hash_count", 0))
if v != 0 or verdict != "GO" or fw_hashes <= 0:
    raise SystemExit(
        f"FATAL: eval_firewall_v1 gate failed: violations={v} verdict={verdict} firewall_text_hash_count={fw_hashes}"
    )
print(f"[cluster-h] Verified eval_firewall_v1 receipt: violations={v} verdict={verdict} text_hashes={fw_hashes} (PASS)")
PYEOF

ARMS_A=(
  "ch_380m_wsd_lr20_f0"
  "ch_380m_wsd_lr15_f0"
  "ch_380m_wsd_lr25_f0"
  "ch_380m_cos_lr20_f0"
  "ch_380m_wsd_lr20_f4"
  "ch_380m_wsd_lr20_hkd"
  "ch_380m_cos_lr15_p35"
  "ch_380m_wsd_lr20_384k"
)

echo "[cluster-h] Stage 1 (Phase A - Herb-380M Clean-Slate Unified): Launching 8 Parallel Arms at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
for gpu in "${!ARMS_A[@]}"; do
  arm="${ARMS_A[$gpu]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$PHASE_A_TRAINER" \
    --campaign cluster_h \
    --arm "$arm" \
    --init-dir "$INIT_380M" \
    --manifest "$PACK_MANIFEST" \
    --bucket-root "$PACK_DIR" \
    --grad-accum "${CLUSTER_H_GRAD_ACCUM:-32}" \
    --micro-batch "${CLUSTER_H_MICRO_BATCH:-8}" \
    --token-budget "${CLUSTER_H_TOKEN_BUDGET:-16384}" \
    --save-every-steps "${CLUSTER_H_SAVE_EVERY:-4000}" \
    --out-dir "$OUT_A/$arm" \
    > "$OUT_A/${arm}.log" 2>&1 &
  PIDS+=($!)
done

FAILS_A=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-h] WARNING: Phase A GPU $idx (${ARMS_A[$idx]}) exited non-zero!"
    FAILS_A=$((FAILS_A + 1))
  fi
done

echo "[cluster-h] Stage 1.5: Screening all Phase A arms on di_fixed1k + Souping top-3..."
mkdir -p "$OUT_A/di1k"
CANDS_A=()
for d in "$OUT_A"/ch_380m_* "$OUT_A"/h380_stage1_head_only; do
  [ -f "$d/model.safetensors" ] && [ -f "$d/joint_head.safetensors" ] && CANDS_A+=("$d")
done

for i in "${!CANDS_A[@]}"; do
  gpu=$((i % 8))
  cdir="${CANDS_A[$i]}"
  tag="$(basename "$cdir")"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$cdir" --name "ch_a_f1k_${tag}" \
    --out-dir "$OUT_A/di1k/${tag}" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_A/di1k/${tag}.log" 2>&1 &
  if [ $(((i + 1) % 8)) -eq 0 ]; then wait; fi
done
wait

# Build Top-3 Soup from best individual Phase A arms and screen it too!
TOP3_DIRS=$("$PY_BIN" - "$OUT_A" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("ch_380m_*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
print(" ".join(r["dir"] for r in rows[:3]))
PYEOF
)
if [ -n "$TOP3_DIRS" ]; then
  # shellcheck disable=SC2086
  "$PY_BIN" "$PHASE_A_TRAINER" --soup-dirs $TOP3_DIRS --soup-out "$OUT_A/soup_ch_380m_top3"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$OUT_A/soup_ch_380m_top3" --name "ch_a_f1k_soup_ch_380m_top3" \
    --out-dir "$OUT_A/di1k/soup_ch_380m_top3" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_A/di1k/soup_ch_380m_top3.log" 2>&1 || true
fi

WINNER_A=$("$PY_BIN" - "$OUT_A" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
(out / "cluster_h_phase_a_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
if rows and rows[0]["di_fixed1k"] >= 48.0:
    print(rows[0]["dir"])
else:
    print("")
PYEOF
)

echo "[cluster-h] Phase A #1 Winner clearing >= 48.0 di_fixed1k: ${WINNER_A:-NONE_BELOW_48}"
if [ -n "$WINNER_A" ] && [ -d "$WINNER_A" ]; then
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WINNER_A" --name "cluster_h_380m_full_o1" \
    --out-dir "$OUT_A/di03_full_o1_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 4 --gpus 8 --no-wandb \
    --model-dir "$WINNER_A" --name "cluster_h_380m_full_o4" \
    --out-dir "$OUT_A/di03_full_o4_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
fi

echo "[cluster-h] Syncing Phase A (Herb-380M) results directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_A" "$B/research/cluster_h_clean_slate_campaign/phase_a_380m" \
  --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*" --exclude "*/ckpt_step_*/*"

# Stage 2 (Phase B - Herb-150M Clean-Slate + 380M->150M Super-Teacher KD on SAME warm cluster!)
if [ -n "$WINNER_A" ] && [ -d "$WINNER_A" ] && [ "${SKIP_PHASE_B:-0}" != "1" ]; then
  echo "[cluster-h] Stage 2 (Phase B - Herb-150M Clean-Slate + 380M->150M KD) starting at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  [ -f "$BASE_150M/model.safetensors" ] || "$HF_BIN" download "${BASE_150M_REPO:-dmis-lab/UltraBERT-150M}" --local-dir "$BASE_150M"
  if "$PY_BIN" "$PHASE_B_TRAINER" --help 2>&1 | grep -q -- "--arm"; then
    ARMS_B=$("$PY_BIN" -c 'import sys; sys.path.insert(0, "'"$REPO_DIR/scripts"'"); import train_herb_150m_from_380m_kd as m; fn = getattr(m, "cluster_h_phase_b_arms", m.default_phase5c_8gpu_arms); print(" ".join(a.name for a in fn()))')
    BPIDS=()
    gpu=0
    for barm in $ARMS_B; do
      CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$PHASE_B_TRAINER" \
        --arm "$barm" \
        --teacher-dir "$WINNER_A" \
        --student-dir "$BASE_150M" \
        --manifest "$PACK_MANIFEST" \
        --bucket-root "$PACK_DIR" \
        --out-dir "$OUT_B/$barm" \
        > "$OUT_B/${barm}.log" 2>&1 &
      BPIDS+=($!)
      gpu=$(( (gpu + 1) % 8 ))
    done
    for pid in "${BPIDS[@]}"; do wait "$pid" || true; done
    mkdir -p "$OUT_B/di1k"
    BCANDS=()
    for d in "$OUT_B"/*; do
      [ -f "$d/model.safetensors" ] && [ -f "$d/joint_head.safetensors" ] && BCANDS+=("$d")
    done
    for i in "${!BCANDS[@]}"; do
      gpu=$((i % 8))
      cdir="${BCANDS[$i]}"
      tag="$(basename "$cdir")"
      CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
        "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
        --mode fixed1k --orders 1 --gpus 1 --no-wandb \
        --model-dir "$cdir" --name "ch_b_f1k_${tag}" \
        --out-dir "$OUT_B/di1k/${tag}" \
        --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
        > "$OUT_B/di1k/${tag}.log" 2>&1 &
      if [ $(((i + 1) % 8)) -eq 0 ]; then wait; fi
    done
    wait
    TOP3_B=$("$PY_BIN" - "$OUT_B" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    if tag.startswith("soup_"):
        continue
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
print(" ".join(r["dir"] for r in rows[:3]))
PYEOF
)
    if [ -n "$TOP3_B" ]; then
      # shellcheck disable=SC2086
      "$PY_BIN" "$PHASE_A_TRAINER" --soup-dirs $TOP3_B --soup-out "$OUT_B/soup_ch_150m_top3"
      CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
        "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
        --mode fixed1k --orders 1 --gpus 1 --no-wandb \
        --model-dir "$OUT_B/soup_ch_150m_top3" --name "ch_b_f1k_soup_ch_150m_top3" \
        --out-dir "$OUT_B/di1k/soup_ch_150m_top3" \
        --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
        > "$OUT_B/di1k/soup_ch_150m_top3.log" 2>&1 || true
    fi
    WINNER_B=$("$PY_BIN" - "$OUT_B" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
(out / "cluster_h_phase_b_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
if rows and rows[0]["di_fixed1k"] >= 43.0:
    print(rows[0]["dir"])
else:
    print("")
PYEOF
)
    echo "[cluster-h] Phase B #1 Winner clearing >= 43.0 di_fixed1k: ${WINNER_B:-NONE_BELOW_43}"
    if [ -n "$WINNER_B" ] && [ -d "$WINNER_B" ]; then
      PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
        "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
        --mode full --orders 1 --gpus 8 --no-wandb \
        --model-dir "$WINNER_B" --name "cluster_h_150m_full_o1" \
        --out-dir "$OUT_B/di03_full_o1_winner" \
        --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
      PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
        "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
        --mode full --orders 4 --gpus 8 --no-wandb \
        --model-dir "$WINNER_B" --name "cluster_h_150m_full_o4" \
        --out-dir "$OUT_B/di03_full_o4_winner" \
        --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
    fi
    echo "[cluster-h] Syncing Phase B (Herb-150M) results directly to HF Bucket..."
    "$HF_BIN" buckets sync "$OUT_B" "$B/research/cluster_h_clean_slate_campaign/phase_b_150m" \
      --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*"
  else
    echo "[cluster-h] WARNING: Phase B trainer does not yet expose --arm; skipping Phase B."
  fi
fi

if [ "$FAILS_A" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS_A" > "$WORK_ROOT/campaign.done"
fi
echo "[cluster-h] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
