#!/usr/bin/env bash
# Cluster D (8x RTX PRO 6000 S): Cross-Basin Born-Again KD Past 43.5+ DI 0.3 (#343/#362)
# Live Ensemble Teacher: 0.5 * wise_a50 (or v1.1.4) + 0.5 * ub_rerank_stage3b_r5
# Protected Replay: stage1 (BANKING77/PhishNChips) + stage2 (API-Bank/RAGTruth) + stage3 (7x H2) + entity_other_v1 + 16K longctx
# Direct HF Bucket <-> /dev/shm (ZERO testforge-hub relay) + Official 8-GPU DI 0.3 (o1 & o4) + zero-idle campaign.done trap!
set -euo pipefail

WORK_ROOT="/dev/shm/cross_basin_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/stage1" "$DATA_DIR/stage2_ready" "$DATA_DIR/stage3_ready" \
         "$DATA_DIR/eval_cal" "$DATA_DIR/data_packs/entity_other_v1" "$DATA_DIR/replay" \
         "$DATA_DIR/base_v114" "$DATA_DIR/wise_a50" "$DATA_DIR/s3b_best_ema" "$OUT_DIR"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

export PYTHONUNBUFFERED=1
export HF_HOME="/dev/shm/work/hf_cache"
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_NATIVE_JIT=1

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR"

echo "[cluster-d] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  if ! pgrep -f "pip install" >/dev/null 2>&1; then break; fi
  sleep 2
done
if ! "$PY_BIN" -c "import huggingface_hub, transformers, safetensors, pyarrow" 2>/dev/null; then
  "$PY_BIN" -m pip install -q --no-cache-dir "huggingface_hub[hf_xet]>=0.36" transformers safetensors pyarrow datasets scipy accelerate
fi
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || echo "$(dirname "$PY_BIN")/hf")"

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
OUT_B="$B/ablation_20261129/herb150m_cross_basin_kd_campaign"

echo "[cluster-d] Stage 0: Direct HF Bucket -> /dev/shm sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v115_campaign/wise_ft_alpha_sweep/wise_a50" "$DATA_DIR/wise_a50"
"$HF_BIN" buckets sync "$B/ablation_20261129/ub_rerank_stage3b_r5/model/best_ema" "$DATA_DIR/s3b_best_ema"
"$HF_BIN" buckets sync "$B/data_packs/entity_other_v1" "$DATA_DIR/data_packs/entity_other_v1"
"$HF_BIN" buckets sync "$B/eval_harness/eval" "$WORK_ROOT/eval_dir"
"$HF_BIN" buckets cp "$B/stage1/v19_stage1_820k_karpo_kd.parquet" "$DATA_DIR/stage1/v19_stage1_820k_karpo_kd.parquet"
"$HF_BIN" buckets cp "$B/stage2_ready/v20_stage2_260k_karpo_kd.parquet" "$DATA_DIR/stage2_ready/v20_stage2_260k_karpo_kd.parquet"
for f in \
  v26_knowledge_arts_120k_karpo_kd.parquet \
  v38_pyexec_32k_karpo_kd.parquet \
  v39_arts_math_60k_karpo_kd.parquet \
  v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet \
  v42_tools_retrieval_arts_60k_karpo_kd.parquet \
  v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet \
  v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet; do
  "$HF_BIN" buckets cp "$B/stage3_ready/$f" "$DATA_DIR/stage3_ready/$f"
done
"$HF_BIN" buckets cp "$B/eval_cal/v11_val_balanced.parquet" "$DATA_DIR/eval_cal/v11_val_balanced.parquet"
"$HF_BIN" buckets cp "$B/ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_longctx_48000.parquet" "$DATA_DIR/replay/replay_longctx_48000.parquet"
"$HF_BIN" buckets cp "$B/ablation_20261129/herb150m_v115_campaign/incumbent_v114_baseline.json" "$OUT_DIR/incumbent_v114_baseline.json"

SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
mkdir -p "$SUITE_DIR"
"$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

RUNNER="$REPO_DIR/scripts/run_cross_basin_ba_kd.py"
echo "[cluster-d] Stage 1: Launching 8 Parallel Cross-Basin Born-Again KD Arms across GPUs 0..7 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()

# GPU 0: wise_a50 init, 0.5*wise_a50 + 0.5*s3b, f4, s1000, beta_ba=0.65
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$RUNNER" \
  --arm-name ba_wisea50_f4_s1000_b65 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/wise_a50" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_wisea50_f4_s1000_b65" \
  --teacher-a-weight 0.50 --beta-ba 0.65 --freeze-below-layer 4 --max-steps 1000 --encoder-lr 8e-6 --seed 4350 \
  > "$OUT_DIR/ba_wisea50_f4_s1000_b65.log" 2>&1 &
PIDS+=($!)

# GPU 1: wise_a50 init, 0.5*wise_a50 + 0.5*s3b, f0 (full 24-layer unfreeze!), s1000, beta_ba=0.70
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$RUNNER" \
  --arm-name ba_wisea50_f0_s1000_b70 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/wise_a50" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_wisea50_f0_s1000_b70" \
  --teacher-a-weight 0.50 --beta-ba 0.70 --freeze-below-layer 0 --max-steps 1000 --encoder-lr 7e-6 --seed 4351 \
  > "$OUT_DIR/ba_wisea50_f0_s1000_b70.log" 2>&1 &
PIDS+=($!)

# GPU 2: wise_a50 init, 0.6*wise_a50 + 0.4*s3b, f4, s1200, lr=1e-5
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$RUNNER" \
  --arm-name ba_wisea50_w60_f4_s1200 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/wise_a50" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_wisea50_w60_f4_s1200" \
  --teacher-a-weight 0.60 --beta-ba 0.65 --freeze-below-layer 4 --max-steps 1200 --encoder-lr 1.0e-5 --seed 4352 \
  > "$OUT_DIR/ba_wisea50_w60_f4_s1200.log" 2>&1 &
PIDS+=($!)

# GPU 3: wise_a50 init, 0.5*v114 + 0.5*s3b (pure v1.1.4 anchor teacher!), f4, s1000
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$RUNNER" \
  --arm-name ba_wisea50_tv114_f4_s1000 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/wise_a50" --teacher-a-dir "$DATA_DIR/base_v114" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_wisea50_tv114_f4_s1000" \
  --teacher-a-weight 0.50 --beta-ba 0.65 --freeze-below-layer 4 --max-steps 1000 --encoder-lr 8e-6 --seed 4353 \
  > "$OUT_DIR/ba_wisea50_tv114_f4_s1000.log" 2>&1 &
PIDS+=($!)

# GPU 4: v1.1.4 init, 0.5*wise_a50 + 0.5*s3b, f4, s1000, lr=9e-6
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$RUNNER" \
  --arm-name ba_v114_f4_s1000_b65 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_v114_f4_s1000_b65" \
  --teacher-a-weight 0.50 --beta-ba 0.65 --freeze-below-layer 4 --max-steps 1000 --encoder-lr 9e-6 --seed 4354 \
  > "$OUT_DIR/ba_v114_f4_s1000_b65.log" 2>&1 &
PIDS+=($!)

# GPU 5: v1.1.4 init, 0.5*v114 + 0.5*s3b, f0 (full unfreeze), s1100, beta_ba=0.75
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$RUNNER" \
  --arm-name ba_v114_tv114_f0_s1100 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_v114_tv114_f0_s1100" \
  --teacher-a-weight 0.50 --beta-ba 0.75 --freeze-below-layer 0 --max-steps 1100 --encoder-lr 7e-6 --seed 4355 \
  > "$OUT_DIR/ba_v114_tv114_f0_s1100.log" 2>&1 &
PIDS+=($!)

# GPU 6: s3b_best_ema init (cross-basin warm-start from s3b!), 0.5*wise_a50 + 0.5*s3b, f0, s1200
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$RUNNER" \
  --arm-name ba_s3b_f0_s1200_b70 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/s3b_best_ema" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_s3b_f0_s1200_b70" \
  --teacher-a-weight 0.50 --beta-ba 0.70 --freeze-below-layer 0 --max-steps 1200 --encoder-lr 1.0e-5 --seed 4356 \
  > "$OUT_DIR/ba_s3b_f0_s1200_b70.log" 2>&1 &
PIDS+=($!)

# GPU 7: wise_a50 init, 8K long-context (max_seq_len=8192) + protected 16K replay, f4, s800
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$RUNNER" \
  --arm-name ba_wisea50_8k_f4_s800 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/wise_a50" --teacher-a-dir "$DATA_DIR/wise_a50" --teacher-b-dir "$DATA_DIR/s3b_best_ema" \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ba_wisea50_8k_f4_s800" \
  --teacher-a-weight 0.50 --beta-ba 0.65 --freeze-below-layer 4 --max-steps 800 --max-seq-len 8192 --encoder-lr 8e-6 --seed 4357 \
  > "$OUT_DIR/ba_wisea50_8k_f4_s800.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-d] WARNING: GPU $idx arm exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[cluster-d] Stage 2: Parallel 8-GPU Screening (grade_v115_candidate.py + di_fixed1k) across all raw + wise_a50/a70..."
INC_JSON="$OUT_DIR/incumbent_v114_baseline.json"
mkdir -p "$OUT_DIR/grades" "$OUT_DIR/di1k"
CANDS=()
for arm_dir in "$OUT_DIR"/ba_*; do
  [ -d "$arm_dir/raw" ] && CANDS+=("$arm_dir/raw")
  [ -d "$arm_dir/wise_a70" ] && CANDS+=("$arm_dir/wise_a70")
done

for i in "${!CANDS[@]}"; do
  gpu=$((i % 8))
  cdir="${CANDS[$i]}"
  tag="$(basename "$(dirname "$cdir")")_$(basename "$cdir")"
  (
    CUDA_VISIBLE_DEVICES=$gpu "$PY_BIN" "$REPO_DIR/scripts/grade_v115_candidate.py" \
      --candidate "$cdir" --incumbent-json "$INC_JSON" \
      --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
      --stage3-ready-dir "$DATA_DIR/stage3_ready" \
      --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
      --out "$OUT_DIR/grades/${tag}.json" --markdown-out "$OUT_DIR/grades/${tag}.md" \
      > "$OUT_DIR/grades/${tag}.log" 2>&1
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
      --mode fixed1k --orders 1 --gpus 1 --no-wandb \
      --model-dir "$cdir" --name "f1k_${tag}" \
      --out-dir "$OUT_DIR/di1k/${tag}" \
      --eval-dir "$WORK_ROOT/eval_dir" --kit-dir "$KIT_DIR" \
      > "$OUT_DIR/di1k/${tag}.log" 2>&1
  ) &
  if [ $(((i + 1) % 8)) -eq 0 ]; then wait; fi
done
wait

echo "[cluster-d] Stage 3: Ranking Candidates & Running Official 8-GPU Full 140k DI 0.3 (o1 + o4) on #1 Winner..."
WINNER_DIR=$("$PY_BIN" - << 'PYEOF'
import json
from pathlib import Path
out = Path("/dev/shm/cross_basin_8gpu/out")
rows = []
for gp in sorted((out / "grades").glob("*.json")):
    tag = gp.stem
    g = json.loads(gp.read_text())
    md = (out / "grades" / f"{tag}.md").read_text() if (out / "grades" / f"{tag}.md").is_file() else ""
    sc_p = out / "di1k" / tag / "scored/scores.json"
    di1k = float(json.loads(sc_p.read_text()).get("decision_index", 0.0)) if sc_p.is_file() else 0.0
    n_pass = md.count("| **PASS** |")
    cand_dir = g.get("candidate_ref") or ""
    rows.append((di1k + (2.0 if n_pass >= 5 else 0.0), di1k, n_pass, tag, cand_dir))
rows.sort(reverse=True)
summary = [{"rank": i + 1, "score": round(r[0], 3), "di_fixed1k": r[1], "passes": r[2], "tag": r[3], "dir": r[4]} for i, r in enumerate(rows)]
(out / "cluster_d_leaderboard.json").write_text(json.dumps(summary, indent=2) + "\n")
print(rows[0][4] if rows and rows[0][4] else "/dev/shm/cross_basin_8gpu/data/wise_a50")
PYEOF
)
echo "[cluster-d] Selected #1 Winner for Official Full 140k DI 0.3: $WINNER_DIR"

# Intermediate sync BEFORE full DI 0.3
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B" --exclude "shards/*" --exclude "*/shards/*" || echo "[cluster-d] WARNING: intermediate HF Bucket sync failed (outputs safe in $OUT_DIR)"

PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
  --mode full --orders 1 --gpus 8 --no-wandb \
  --model-dir "$WINNER_DIR" --name "cluster_d_winner_full_o1" \
  --out-dir "$OUT_DIR/di03_full_o1_winner" \
  --kit-dir "$KIT_DIR" --suite-dir "$SUITE_DIR"

PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
  --mode full --orders 4 --gpus 8 --no-wandb \
  --model-dir "$WINNER_DIR" --name "cluster_d_winner_full_o4" \
  --out-dir "$OUT_DIR/di03_full_o4_winner" \
  --kit-dir "$KIT_DIR" --suite-dir "$SUITE_DIR"

echo "[cluster-d] Stage 4: Final Direct Vast -> HF Bucket sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B" --exclude "shards/*" --exclude "*/shards/*" || echo "[cluster-d] WARNING: final HF Bucket sync failed (outputs safe in $OUT_DIR until offloaded!)"
if [ "$FAILS" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS" > "$WORK_ROOT/campaign.done"
fi
echo "[cluster-d] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
