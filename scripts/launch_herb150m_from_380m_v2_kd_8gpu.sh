#!/usr/bin/env bash
# Phase B: Born-Again Herb-380M v2 -> Herb-150M Super-Teacher KD 8-GPU Launcher
# - Direct HF Bucket <-> /dev/shm staging (ZERO testforge-hub NAT relay)
# - Fail-closed eval_firewall_v1 check (violations == 0, verdict == "GO", firewall_text_hash_count > 0) BEFORE Step 1
# - Stage 1: 8 parallel cluster_h_phase_b_arms() on GPUs 0-7 (--campaign cluster_h)
# - Stage 1.5: di_fixed1k screening + Top-3 Soup (soup_h150_v2_kd_top3) + scalar rank_gate [] check + grade_v115_candidate.py
# - Stage 2: Winner clearing di_fixed1k >= 43.0 -> Official Full 140k DI 0.3 (o1 + o4)
# - Stage 3: Direct HF Bucket sync (`research/herb_150m_from_380m_v2_kd_campaign/`) + `campaign.done` zero-idle sentinel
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

WORK_ROOT="${WORK_ROOT:-/dev/shm/herb_150m_kd_8gpu}"
SHM_AVAIL_GB=$(df -BG /dev/shm | awk 'NR==2{gsub("G","",$4); print $4}')
if [ "${SHM_AVAIL_GB:-0}" -lt 40 ]; then
  echo "[h150-kd] WARNING: /dev/shm has only ${SHM_AVAIL_GB}G (<40G); falling back to /workspace/herb_150m_kd_8gpu"
  WORK_ROOT="/workspace/herb_150m_kd_8gpu"
fi
echo "[h150-kd] Using WORK_ROOT=$WORK_ROOT (/dev/shm avail=${SHM_AVAIL_GB}G)"

DATA_DIR="$WORK_ROOT/data"
PACK_DIR="$WORK_ROOT/v2_pack"
TEACHER_DIR="${TEACHER_380M_DIR:-$WORK_ROOT/teacher_380m}"
STUDENT_150M="${STUDENT_150M:-dmis-lab/UltraBERT-150M}"
OUT_DIR="$WORK_ROOT/out"
SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
mkdir -p "$DATA_DIR/eval_harness" "$DATA_DIR/data_packs/entity_other_v1" "$DATA_DIR/eval_cal" \
         "$DATA_DIR/stage3_ready" "$PACK_DIR" "$TEACHER_DIR" \
         "$WORK_ROOT/eval_dir" "$SUITE_DIR" "$OUT_DIR/di1k" "$OUT_DIR/grades"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || true)"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

if [ "${SKIP_PIP_WAIT:-0}" != "1" ]; then
  echo "[h150-kd] Waiting for pip bootstrap (if still running)..."
  for _i in $(seq 1 90); do
    [ -f /tmp/pip_onstart.done ] && break
    sleep 2
  done
fi

B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
TEACHER_BUCKET_SUBPATH="${TEACHER_BUCKET_SUBPATH:-research/herb_380m_v2_campaign/soup_h380_v2_top3}"
PACK_BUCKET_SUBPATH="${PACK_BUCKET_SUBPATH:-data_packs/herb_380m_v2_pack}"
OUT_BUCKET_SUBPATH="${OUT_BUCKET_SUBPATH:-research/herb_150m_from_380m_v2_kd_campaign}"
PACK_MANIFEST="$PACK_DIR/manifest.json"
FIREWALL_JSON="$DATA_DIR/eval_harness/eval_firewall_v1.json"
TRAINER="$REPO_DIR/scripts/train_herb_150m_from_380m_kd.py"
SOUP_HELPER="$REPO_DIR/scripts/train_herb_380m_8gpu.py"
GRADER="$REPO_DIR/scripts/grade_v115_candidate.py"
DI03_GATE_THRESHOLD="${DI03_GATE_THRESHOLD:-43.0}"

echo "[h150-kd] Stage 0: Staging 380M teacher ($TEACHER_BUCKET_SUBPATH), pack ($PACK_BUCKET_SUBPATH), and eval suites into /dev/shm..."
[ -f "$TEACHER_DIR/model.safetensors" ] || "$HF_BIN" buckets sync "$B/$TEACHER_BUCKET_SUBPATH" "$TEACHER_DIR"
[ -f "$PACK_MANIFEST" ] || "$HF_BIN" buckets sync "$B/$PACK_BUCKET_SUBPATH" "$PACK_DIR"
[ -f "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval/fixed-1k.jsonl.gz" "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz"
[ -f "$FIREWALL_JSON" ] || "$HF_BIN" buckets cp "$B/eval_harness/eval_firewall_v1.json" "$FIREWALL_JSON"
[ -f "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" ] || "$HF_BIN" buckets cp "$B/data_packs/entity_other_v1/eval_sealed.jsonl" "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl"
[ -f "$DATA_DIR/eval_cal/v11_val_balanced.parquet" ] || "$HF_BIN" buckets cp "$B/eval_cal/v11_val_balanced.parquet" "$DATA_DIR/eval_cal/v11_val_balanced.parquet"
for hf_f in v38_pyexec_32k_karpo_kd.parquet v39_arts_math_60k_karpo_kd.parquet v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet; do
  [ -f "$DATA_DIR/stage3_ready/$hf_f" ] || "$HF_BIN" buckets cp "$B/stage3_ready/$hf_f" "$DATA_DIR/stage3_ready/$hf_f"
done
[ -d "$SUITE_DIR/eval" ] || "$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

# Fail-closed eval_firewall_v1 launch gate BEFORE training step 1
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
print(f"[h150-kd] Verified eval_firewall_v1 receipt: violations={v} verdict={verdict} text_hashes={fw_hashes} (PASS)")
PYEOF

ARMS=(
  "ch150_kd_wsd1_s1"
  "ch150_kd_cos_s2"
  "ch150_kd_t20_s3"
  "ch150_kd_hid20_s4"
  "ch150_kd_rel20_s5"
  "ch150_kd_lr3e5_s6"
  "ch150_kd_s2500_cos_s7"
  "ch150_kd_s3000_wsd1_s8"
)

EXTRA_KD_ARGS=()
if [ -n "${HERB_150M_KD_STEPS:-}" ]; then
  EXTRA_KD_ARGS+=(--steps "$HERB_150M_KD_STEPS")
fi
if [ -n "${HERB_150M_KD_HEAD_WARMUP_STEPS:-}" ]; then
  EXTRA_KD_ARGS+=(--head-warmup-steps "$HERB_150M_KD_HEAD_WARMUP_STEPS")
fi

echo "[h150-kd] Stage 1: Launching 8 Parallel Phase B 380M->150M KD Arms at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
for gpu in "${!ARMS[@]}"; do
  arm="${ARMS[$gpu]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$TRAINER" \
    --campaign cluster_h \
    --arm "$arm" \
    --teacher-dir "$TEACHER_DIR" \
    --student-dir "$STUDENT_150M" \
    --manifest "$PACK_MANIFEST" \
    --bucket-root "$PACK_DIR" \
    --grad-accum "${HERB_150M_KD_GRAD_ACCUM:-16}" \
    --max-seq-len "${HERB_150M_KD_MAX_SEQ_LEN:-4096}" \
    "${EXTRA_KD_ARGS[@]}" \
    --out-dir "$OUT_DIR/$arm" \
    > "$OUT_DIR/${arm}.log" 2>&1 &
  PIDS+=($!)
done

for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[h150-kd] WARNING: GPU $idx (${ARMS[$idx]}) exited non-zero!"
  fi
done

echo "[h150-kd] Stage 1.5: Screening all Phase B arms on di_fixed1k + Souping top-3..."
CANDS=()
for d in "$OUT_DIR"/ch150_kd_*; do
  [ -f "$d/model.safetensors" ] && [ -f "$d/joint_head.safetensors" ] && CANDS+=("$d")
done

for i in "${!CANDS[@]}"; do
  gpu=$((i % 8))
  cdir="${CANDS[$i]}"
  tag="$(basename "$cdir")"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$cdir" --name "h150_kd_f1k_${tag}" \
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
for sd in sorted((out / "di1k").glob("ch150_kd_*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
print(" ".join(r["dir"] for r in rows[:3]))
PYEOF
)
if [ -n "$TOP3_DIRS" ] && [ -f "$SOUP_HELPER" ]; then
  # shellcheck disable=SC2086
  "$PY_BIN" "$SOUP_HELPER" --soup-dirs $TOP3_DIRS --soup-out "$OUT_DIR/soup_h150_v2_kd_top3"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode fixed1k --orders 1 --gpus 1 --no-wandb \
    --model-dir "$OUT_DIR/soup_h150_v2_kd_top3" --name "h150_kd_f1k_soup_h150_v2_kd_top3" \
    --out-dir "$OUT_DIR/di1k/soup_h150_v2_kd_top3" \
    --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
    > "$OUT_DIR/di1k/soup_h150_v2_kd_top3.log" 2>&1 || true
fi

# Verify scalar rank_gate [] (0-D FP32) across all exported checkpoints for Candle Rust parity
"$PY_BIN" - "$OUT_DIR" << 'PYEOF'
import sys
from pathlib import Path
from safetensors import safe_open
out = Path(sys.argv[1])
checked = 0
for jh in sorted(out.glob("*/joint_head.safetensors")):
    with safe_open(str(jh), framework="pt") as f:
        if "rank_gate" not in f.keys():
            raise SystemExit(f"FATAL: missing rank_gate in {jh}")
        rg = f.get_tensor("rank_gate")
        if tuple(rg.shape) != ():
            raise SystemExit(f"FATAL: {jh} rank_gate shape={tuple(rg.shape)} != () (Candle Rust requires 0-D scalar)")
        checked += 1
print(f"[h150-kd] Verified scalar rank_gate () across {checked} exported checkpoints (PASS)")
PYEOF

# Run grade_v115_candidate.py on soup_h150_v2_kd_top3 + top-3 individuals unless skipped
if [ "${SKIP_GRADE_V115:-0}" != "1" ] && [ -f "$GRADER" ]; then
  INC_JSON="$OUT_DIR/grades/incumbent_v114_baseline.json"
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$GRADER" --baseline-only \
    --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
    --stage3-ready-dir "$DATA_DIR/stage3_ready" \
    --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
    --out "$INC_JSON" > "$OUT_DIR/grades/incumbent.log" 2>&1 || true

  for gdir in "$OUT_DIR/soup_h150_v2_kd_top3" $TOP3_DIRS; do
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

WINNER=$("$PY_BIN" - "$OUT_DIR" "$DI03_GATE_THRESHOLD" << 'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
thresh = float(sys.argv[2])
rows = []
for sd in sorted((out / "di1k").glob("*/summary.json")):
    tag = sd.parent.name
    s = json.loads(sd.read_text())
    rows.append({"tag": tag, "di_fixed1k": float(s.get("balanced_skill", 0.0)), "dir": str(out / tag)})
rows.sort(key=lambda r: r["di_fixed1k"], reverse=True)
(out / "herb_150m_kd_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
if rows and rows[0]["di_fixed1k"] >= thresh:
    print(rows[0]["dir"])
else:
    print("")
PYEOF
)

echo "[h150-kd] #1 Winner clearing >= ${DI03_GATE_THRESHOLD} di_fixed1k: ${WINNER:-NONE_BELOW_THRESHOLD}"
if [ -n "$WINNER" ] && [ -d "$WINNER" ]; then
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WINNER" --name "herb_150m_kd_full_o1" \
    --out-dir "$OUT_DIR/di03_full_o1_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" \
    "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 4 --gpus 8 --no-wandb \
    --model-dir "$WINNER" --name "herb_150m_kd_full_o4" \
    --out-dir "$OUT_DIR/di03_full_o4_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
fi

echo "[h150-kd] Stage 3: Syncing Herb-150M KD results directly to HF Bucket ($OUT_BUCKET_SUBPATH)..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/$OUT_BUCKET_SUBPATH" \
  --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*" --exclude "*/ckpt_step_*/*"

echo "OK" > "$WORK_ROOT/campaign.done"
echo "[h150-kd] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
