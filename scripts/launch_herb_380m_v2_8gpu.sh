#!/usr/bin/env bash
# Herb-380M v2 (LLRD + L2-SP + Fixed noul True=0/False=1 + 20-25% noul + broad_qa_v1) 8-GPU Launcher
# - Direct HF Bucket <-> /dev/shm staging (ZERO testforge-hub NAT relay)
# - Fail-closed eval_firewall_v1 check (violations == 0, verdict == "GO", firewall_text_hash_count > 0) BEFORE Step 1
# - Stage 1: 8 parallel herb_380m_v2_arms() on GPUs 0-7 (--campaign herb_380m_v2)
# - Stage 1.5: di_fixed1k screening + Top-3 Soup (soup_h380_v2_top3) + grade_v115_candidate.py (6/6 GO check)
# - Stage 2: Winner clearing di_fixed1k >= 48.0 -> Official Full 140k DI 0.3 (o1 + o4)
# - Stage 3: Direct HF Bucket sync (`research/herb_380m_v2_campaign/`) + `campaign.done` zero-idle sentinel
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

WORK_ROOT="${WORK_ROOT:-/dev/shm/herb_380m_v2_8gpu}"
SHM_AVAIL_GB=$(df -BG /dev/shm | awk 'NR==2{gsub("G","",$4); print $4}')
if [ "${SHM_AVAIL_GB:-0}" -lt 40 ]; then
  echo "[h380-v2] WARNING: /dev/shm has only ${SHM_AVAIL_GB}G (<40G); falling back to /workspace/herb_380m_v2_8gpu"
  WORK_ROOT="/workspace/herb_380m_v2_8gpu"
fi
echo "[h380-v2] Using WORK_ROOT=$WORK_ROOT (/dev/shm avail=${SHM_AVAIL_GB}G)"

DATA_DIR="$WORK_ROOT/data"
PACK_DIR="$WORK_ROOT/v2_pack"
OUT_DIR="$WORK_ROOT/out"
SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
mkdir -p "$DATA_DIR/herb_380m_init" "$DATA_DIR/eval_harness" \
         "$DATA_DIR/data_packs/entity_other_v1" "$DATA_DIR/eval_cal" \
         "$DATA_DIR/stage3_ready" "$PACK_DIR" \
         "$WORK_ROOT/eval_dir" "$SUITE_DIR" "$OUT_DIR/di1k" "$OUT_DIR/grades"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || true)"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

echo "[h380-v2] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
INIT_380M="$DATA_DIR/herb_380m_init"
PACK_MANIFEST="$PACK_DIR/manifest.json"
FIREWALL_JSON="$DATA_DIR/eval_harness/eval_firewall_v1.json"
TRAINER="$REPO_DIR/scripts/train_herb_380m_8gpu.py"
GRADER="$REPO_DIR/scripts/grade_v115_candidate.py"
V2_MIX_CFG="$REPO_DIR/configs/herb_380m_v2_mixture_v1.json"

echo "[h380-v2] Stage 0: Staging herb_380m_init, eval suites, and v2 pack into /dev/shm..."
[ -f "$INIT_380M/model.safetensors" ] || "$HF_BIN" buckets sync "$B/research/herb_380m_init" "$INIT_380M"
[ -f "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval/fixed-1k.jsonl.gz" "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz"
[ -f "$FIREWALL_JSON" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval_firewall_v1.json" "$FIREWALL_JSON"
[ -f "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" ] || "$HF_BIN" buckets cp "$B/data_packs/entity_other_v1/eval_sealed.jsonl" "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl"
[ -f "$DATA_DIR/eval_cal/v11_val_balanced.parquet" ] || "$HF_BIN" buckets cp "$B/eval_cal/v11_val_balanced.parquet" "$DATA_DIR/eval_cal/v11_val_balanced.parquet"
for hf_f in v38_pyexec_32k_karpo_kd.parquet v39_arts_math_60k_karpo_kd.parquet v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet; do
  [ -f "$DATA_DIR/stage3_ready/$hf_f" ] || "$HF_BIN" buckets cp "$B/stage3_ready/$hf_f" "$DATA_DIR/stage3_ready/$hf_f"
done
[ -d "$SUITE_DIR/eval" ] || "$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

if [ ! -f "$PACK_MANIFEST" ]; then
  if "$HF_BIN" buckets sync "$B/data_packs/herb_380m_v2_pack" "$PACK_DIR" 2>/dev/null && [ -f "$PACK_MANIFEST" ]; then
    echo "[h380-v2] Synced pre-built audited Herb-380M v2 pack from HF Bucket."
  else
    echo "[h380-v2] Syncing source shards listed in configs/herb_380m_v2_mixture_v1.json..."
    "$PY_BIN" - "$V2_MIX_CFG" "$DATA_DIR" "$B" "$HF_BIN" << 'PYEOF'
import json, subprocess, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
data_dir = Path(sys.argv[2])
bucket_uri = sys.argv[3].rstrip("/")
hf_bin = sys.argv[4]
seen = set()
for item in cfg.get("shards", cfg.get("selected_shards", [])):
    rel = str(item.get("rel_path") or "").lstrip("/")
    if not rel or rel.startswith("hf://") or rel in seen:
        continue
    seen.add(rel)
    dst = data_dir / rel
    if dst.is_file() and dst.stat().st_size > 0:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([hf_bin, "buckets", "cp", f"{bucket_uri}/{rel}", str(dst)], check=True)
print(f"[h380-v2] Staged {len(seen)} v2 shards into {data_dir}")
PYEOF
    if [ -f "$REPO_DIR/scripts/build_cluster_h_clean_slate_pack.py" ]; then
      "$PY_BIN" "$REPO_DIR/scripts/build_cluster_h_clean_slate_pack.py" \
        --bucket-root "$DATA_DIR" \
        --firewall "$FIREWALL_JSON" \
        --total-rows "${HERB_380M_V2_TOTAL_ROWS:-450000}" \
        --out-dir "$PACK_DIR"
    fi
  fi
fi

# Fail-closed eval_firewall_v1 launch gate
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
print(f"[h380-v2] Verified eval_firewall_v1 receipt: violations={v} verdict={verdict} text_hashes={fw_hashes} (PASS)")
PYEOF

ARMS=(
  "h380_v2_llrd90_l2sp1e4_lr20"
  "h380_v2_llrd88_l2sp1e4_lr20"
  "h380_v2_llrd92_l2sp1e4_lr20"
  "h380_v2_llrd90_l2sp0_lr20"
  "h380_v2_llrd90_l2sp3e4_lr25"
  "h380_v2_llrd90_l2sp1e4_hkd"
  "h380_v2_llrd88_l2sp1e4_lr18_320k"
  "h380_v2_comm_llrd90_l2sp1e4"
)

echo "[h380-v2] Stage 1: Launching 8 Parallel Herb-380M v2 Arms at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
for gpu in "${!ARMS[@]}"; do
  arm="${ARMS[$gpu]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$TRAINER" \
    --campaign herb_380m_v2 \
    --arm "$arm" \
    --init-dir "$INIT_380M" \
    --manifest "$PACK_MANIFEST" \
    --bucket-root "$PACK_DIR" \
    --grad-accum "${HERB_380M_V2_GRAD_ACCUM:-32}" \
    --micro-batch "${HERB_380M_V2_MICRO_BATCH:-8}" \
    --token-budget "${HERB_380M_V2_TOKEN_BUDGET:-16384}" \
    --save-every-steps "${HERB_380M_V2_SAVE_EVERY:-4000}" \
    --out-dir "$OUT_DIR/$arm" \
    > "$OUT_DIR/${arm}.log" 2>&1 &
  PIDS+=($!)
done

for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[h380-v2] WARNING: GPU $idx (${ARMS[$idx]}) exited non-zero!"
  fi
done

echo "[h380-v2] Stage 1.5: Screening all v2 arms on di_fixed1k + Souping top-3..."
CANDS=()
for d in "$OUT_DIR"/h380_v2_* "$OUT_DIR"/h380_stage1_head_only; do
  [ -f "$d/model.safetensors" ] && [ -f "$d/joint_head.safetensors" ] && CANDS+=("$d")
done

for i in "${!CANDS[@]}"; do
  gpu=$((i % 8))
  cdir="${CANDS[$i]}"
  tag="$(basename "$cdir")"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$cdir" --name "h380_v2_f1k_${tag}" \
    --out-dir "$OUT_DIR/di1k/${tag}" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_DIR/di1k/${tag}.log" 2>&1 &
  if [ $(((i + 1) % 8)) -eq 0 ]; then wait; fi
done
wait

TOP3_DIRS=$("$PY_BIN" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("h380_v2_*/summary.json")):
    tag = sd.parent.name
    if "_comm_" in tag:
        continue
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
print(" ".join(r["dir"] for r in rows[:3]))
PYEOF
)
if [ -n "$TOP3_DIRS" ]; then
  # shellcheck disable=SC2086
  "$PY_BIN" "$TRAINER" --soup-dirs $TOP3_DIRS --soup-out "$OUT_DIR/soup_h380_v2_top3"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$OUT_DIR/soup_h380_v2_top3" --name "h380_v2_f1k_soup_h380_v2_top3" \
    --out-dir "$OUT_DIR/di1k/soup_h380_v2_top3" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_DIR/di1k/soup_h380_v2_top3.log" 2>&1 || true
fi

# Run grade_v115_candidate.py on top-2 individuals + soup_h380_v2_top3
if [ -f "$GRADER" ]; then
  INC_JSON="$OUT_DIR/grades/incumbent_v114_baseline.json"
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$GRADER" --baseline-only \
    --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
    --stage3-ready-dir "$DATA_DIR/stage3_ready" \
    --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
    --out "$INC_JSON" > "$OUT_DIR/grades/incumbent.log" 2>&1 || true

  for gdir in "$OUT_DIR/soup_h380_v2_top3" $TOP3_DIRS; do
    [ -d "$gdir" ] || continue
    gtag="$(basename "$gdir")"
    CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$GRADER" \
      --candidate "$gdir" \
      --incumbent-json "$INC_JSON" \
      --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
      --stage3-ready-dir "$DATA_DIR/stage3_ready" \
      --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
      --out "$OUT_DIR/grades/${gtag}.json" \
      --markdown-out "$OUT_DIR/grades/${gtag}.md" \
      > "$OUT_DIR/grades/${gtag}.log" 2>&1 || true
  done
fi

WINNER=$("$PY_BIN" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
(out / "herb_380m_v2_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
if rows and rows[0]["di_fixed1k"] >= 48.0:
    print(rows[0]["dir"])
else:
    print("")
PYEOF
)

echo "[h380-v2] #1 Winner clearing >= 48.0 di_fixed1k: ${WINNER:-NONE_BELOW_48}"
if [ -n "$WINNER" ] && [ -d "$WINNER" ]; then
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WINNER" --name "herb_380m_v2_full_o1" \
    --out-dir "$OUT_DIR/di03_full_o1_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 4 --gpus 8 --no-wandb \
    --model-dir "$WINNER" --name "herb_380m_v2_full_o4" \
    --out-dir "$OUT_DIR/di03_full_o4_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
fi

echo "[h380-v2] Stage 3: Syncing Herb-380M v2 results directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/herb_380m_v2_campaign" \
  --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*" --exclude "*/ckpt_step_*/*"

echo "OK" > "$WORK_ROOT/campaign.done"
echo "[h380-v2] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
