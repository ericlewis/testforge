#!/usr/bin/env bash
# Cluster E (8x RTX PRO 6000): Domain-Routed 3-Teacher DI 43.5+ Campaign (#411/#414)
# Erases the exact Cluster D regressions (API-Bank -3.21pp, POP909 -2.65pp, Humicroedit -1.67pp,
# CRUXEval -1.40pp, Home Appliance -1.14pp, PhishNChips -1.35pp) via v55_gen4_alltypes + v36_statemachine +
# v37_arts_know_prog + 3x stage2_ready + Domain-Routed (v1.1.4+s3b on protected, Cluster D #1 on H2/Entity)!
set -euo pipefail

WORK_ROOT="/dev/shm/cluster_e_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/stage1" "$DATA_DIR/stage2_ready" "$DATA_DIR/stage3_ready" \
         "$DATA_DIR/eval_cal" "$DATA_DIR/data_packs/entity_other_v1" "$DATA_DIR/replay" \
         "$DATA_DIR/base_v114" "$DATA_DIR/cd_winner" "$DATA_DIR/s3b_best_ema" "$WORK_ROOT/eval_dir" "$OUT_DIR"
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

echo "[cluster-e] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
echo "[cluster-e] Stage 0: Syncing teachers + v55/v36/v37/stage1/stage2/stage3/entity/replay into /dev/shm..."
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_cross_basin_kd_campaign/ba_wisea50_f0_s1000_b70/raw" "$DATA_DIR/cd_winner"
"$HF_BIN" buckets sync "$B/ablation_20261129/ub_rerank_born_again_r5/model/best_ema" "$DATA_DIR/s3b_best_ema"
"$HF_BIN" buckets sync "$B/data_packs/entity_other_v1" "$DATA_DIR/data_packs/entity_other_v1"
"$HF_BIN" buckets cp "$B/stage1/v19_stage1_820k_karpo_kd.parquet" "$DATA_DIR/stage1/v19_stage1_820k_karpo_kd.parquet"
"$HF_BIN" buckets cp "$B/stage2_ready/v20_stage2_260k_karpo_kd.parquet" "$DATA_DIR/stage2_ready/v20_stage2_260k_karpo_kd.parquet"
for f in \
  v55_gen4_v47_alltypes_allow380_500k.parquet \
  v36_universal_statemachine_96k.parquet \
  v37_arts_knowledge_prog_80k.parquet \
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
"$HF_BIN" buckets cp "$B/eval_harness/eval/fixed-1k.jsonl.gz" "$WORK_ROOT/eval_dir/fixed-1k.jsonl.gz"

SUITE_DIR="$WORK_ROOT/suite-0.3"
KIT_DIR="$WORK_ROOT/decision-index"
VELA_DIR="$WORK_ROOT/vela3_fast"
VELA_PQ="$DATA_DIR/vela3_gold_gated_32k.parquet"
mkdir -p "$SUITE_DIR" "$VELA_DIR"
"$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
[ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"

echo "[cluster-e] Stage 0.5 (Phase 5A): Downloading Apache-2.0 vllm-sr/vela3-fast (50.36 DI 0.3) & extracting 32k gold-gated 2-order KD logits across 8 GPUs..."
"$HF_BIN" download vllm-sr/vela3-fast --local-dir "$VELA_DIR" \
  --include "model.safetensors" "config.json" "vela3_config.json" "tokenizer*" "*.py"
if [ ! -f "$VELA_PQ" ]; then
  "$PY_BIN" "$REPO_DIR/scripts/extract_vela3_parallel_8gpu.py" \
    --data-dir "$DATA_DIR" --vela-dir "$VELA_DIR" --out-parquet "$VELA_PQ" \
    --gpus 8 --scale 0.5 --t-vela 1.2 --seed 5501
  "$HF_BIN" buckets cp "$VELA_PQ" "$B/data_packs/vela3_gold_gated_32k_cluster_e.parquet" || true
fi

RUNNER="$REPO_DIR/scripts/run_cluster_e_di435.py"
echo "[cluster-e] Stage 1: Launching 8 Parallel DI 44-45+ Arms (4x Phase 5A Vela3 Super-Teacher + 4x Domain-Routed 3-Teacher) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()

# GPU 0 (Phase 5A Vela3): v1.1.4 init + 32k Vela3 (50.36) gold-gated soft targets (beta_ba=0.35 -> 65% Vela+Karpo KD!), f0, s1200
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$RUNNER" \
  --arm-name ce_vela_v114_f0_s1200 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_vela_v114_f0_s1200" \
  --vela-parquet "$VELA_PQ" --vela-rows 32000 \
  --teacher-a-weight 0.70 --teacher-c-weight 0.75 --beta-ba 0.35 --freeze-below-layer 0 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 12000 --v37-rows 12000 \
  --max-steps 1200 --encoder-lr 8.0e-6 --seed 4450 \
  > "$OUT_DIR/ce_vela_v114_f0_s1200.log" 2>&1 &
PIDS+=($!)

# GPU 1 (Phase 5A Vela3): v1.1.4 init + 32k Vela3 (50.36) gold-gated soft targets, f4, beta_ba=0.35, s1200
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$RUNNER" \
  --arm-name ce_vela_v114_f4_s1200 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_vela_v114_f4_s1200" \
  --vela-parquet "$VELA_PQ" --vela-rows 32000 \
  --teacher-a-weight 0.70 --teacher-c-weight 0.75 --beta-ba 0.35 --freeze-below-layer 4 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 12000 --v37-rows 12000 \
  --max-steps 1200 --encoder-lr 1.0e-5 --seed 4451 \
  > "$OUT_DIR/ce_vela_v114_f4_s1200.log" 2>&1 &
PIDS+=($!)

# GPU 2 (Phase 5A Vela3): Cluster D #1 init (95.45% Demo01, 79.25% H2!) + 32k Vela3 (50.36) gold-gated repair, f0, s1000
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$RUNNER" \
  --arm-name ce_vela_cdwin_f0_s1000 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/cd_winner" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_vela_cdwin_f0_s1000" \
  --vela-parquet "$VELA_PQ" --vela-rows 32000 \
  --teacher-a-weight 0.75 --teacher-c-weight 0.85 --beta-ba 0.45 --freeze-below-layer 0 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 12000 --v37-rows 12000 \
  --stage3-per-file 3000 --entity-mult 2 --max-steps 1000 --encoder-lr 6.5e-6 --seed 4452 \
  > "$OUT_DIR/ce_vela_cdwin_f0_s1000.log" 2>&1 &
PIDS+=($!)

# GPU 3 (Phase 5A Vela3 High-KD): v1.1.4 init + 32k Vela3 (50.36) w/ beta_ba=0.25 (75% Vela+Karpo super-teacher!), f0, s1300
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$RUNNER" \
  --arm-name ce_vela_v114_highkd_f0 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_vela_v114_highkd_f0" \
  --vela-parquet "$VELA_PQ" --vela-rows 32000 \
  --teacher-a-weight 0.70 --teacher-c-weight 0.75 --beta-ba 0.25 --freeze-below-layer 0 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 12000 --v37-rows 12000 \
  --max-steps 1300 --encoder-lr 9.0e-6 --seed 4453 \
  > "$OUT_DIR/ce_vela_v114_highkd_f0.log" 2>&1 &
PIDS+=($!)

# GPU 4 (Control Domain-Routed): v1.1.4 init, Domain-Routed 3-Teacher + heavy API-Bank 52k + v55/v36/v37, f0, s1200
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$RUNNER" \
  --arm-name ce_v114_routed_f0_s1200 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_v114_routed_f0_s1200" \
  --teacher-a-weight 0.75 --teacher-c-weight 0.75 --beta-ba 0.75 --freeze-below-layer 0 \
  --stage1-rows 28000 --stage2-rows 52000 --v55-rows 36000 --v36-rows 14000 --v37-rows 14000 \
  --max-steps 1200 --encoder-lr 7.0e-6 --seed 4454 \
  > "$OUT_DIR/ce_v114_routed_f0_s1200.log" 2>&1 &
PIDS+=($!)

# GPU 5 (Control Surgical Repair): Cluster D #1 init, surgical protected repair (API-Bank/v55/v36/v37), f0, lr=5.5e-6, s900
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$RUNNER" \
  --arm-name ce_cdwin_repair_f0_s900 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/cd_winner" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_cdwin_repair_f0_s900" \
  --teacher-a-weight 0.75 --teacher-c-weight 0.85 --beta-ba 0.80 --freeze-below-layer 0 \
  --stage1-rows 28000 --stage2-rows 52000 --v55-rows 36000 --v36-rows 14000 --v37-rows 14000 \
  --stage3-per-file 3000 --entity-mult 2 --max-steps 900 --encoder-lr 5.5e-6 --seed 4455 \
  > "$OUT_DIR/ce_cdwin_repair_f0_s900.log" 2>&1 &
PIDS+=($!)

# GPU 6 (Control 8K LongCtx + Vela3): v1.1.4 init, max_seq_len=8192 + 16k Vela3 + v36_statemachine + v55, f4, s900
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$RUNNER" \
  --arm-name ce_vela_8k_routed_f4 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/base_v114" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_vela_8k_routed_f4" \
  --vela-parquet "$VELA_PQ" --vela-rows 16000 \
  --teacher-a-weight 0.70 --teacher-c-weight 0.75 --beta-ba 0.45 --freeze-below-layer 4 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 14000 --v37-rows 12000 \
  --max-steps 900 --max-seq-len 8192 --encoder-lr 8.0e-6 --seed 4456 \
  > "$OUT_DIR/ce_vela_8k_routed_f4.log" 2>&1 &
PIDS+=($!)

# GPU 7 (Cross-Basin s3b + Vela3): s3b init + 32k Vela3 (50.36) + Domain-Routed teachers, f0, s1300
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$RUNNER" \
  --arm-name ce_s3b_vela_f0_s1300 --data-dir "$DATA_DIR" \
  --init-dir "$DATA_DIR/s3b_best_ema" --teacher-a-dir "$DATA_DIR/base_v114" \
  --teacher-b-dir "$DATA_DIR/s3b_best_ema" --teacher-c-dir "$DATA_DIR/cd_winner" --domain-routed-teachers \
  --base-v114-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/ce_s3b_vela_f0_s1300" \
  --vela-parquet "$VELA_PQ" --vela-rows 32000 \
  --teacher-a-weight 0.65 --teacher-c-weight 0.70 --beta-ba 0.40 --freeze-below-layer 0 \
  --stage1-rows 20000 --stage2-rows 24000 --v55-rows 20000 --v36-rows 12000 --v37-rows 12000 \
  --max-steps 1300 --encoder-lr 1.0e-5 --seed 4457 \
  > "$OUT_DIR/ce_s3b_vela_f0_s1300.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-e] WARNING: GPU $idx arm exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[cluster-e] Stage 2: Parallel 8-GPU Screening (grade_v115_candidate + di_fixed1k) across all raw + wise_a70..."
INC_JSON="$OUT_DIR/incumbent_v114_baseline.json"
mkdir -p "$OUT_DIR/grades" "$OUT_DIR/di1k"
CANDS=()
for arm_dir in "$OUT_DIR"/ce_*; do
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

echo "[cluster-e] Stage 3: Ranking Candidates & Running Official 8-GPU Full 140k DI 0.3 (o1 + o4) on #1 Winner..."
WINNER_DIR=$("$PY_BIN" - << 'PYEOF'
import json
from pathlib import Path
out = Path("/dev/shm/cluster_e_8gpu/out")
rows = []
for gp in sorted((out / "grades").glob("*.json")):
    tag = gp.stem
    g = json.loads(gp.read_text())
    gt = g.get("gates") or {}
    passes = int(gt.get("passed_count") or 0)
    d1k_p = out / "di1k" / tag / "summary.json"
    d1k = json.loads(d1k_p.read_text()).get("balanced_skill", 0.0) if d1k_p.is_file() else 0.0
    score = d1k + (2.0 if passes >= 6 else 0.0)
    rows.append({"tag": tag, "passes": passes, "di_fixed1k": d1k, "score": score, "dir": g.get("candidate_ref", "")})
rows.sort(key=lambda r: (r["passes"] >= 6, r["di_fixed1k"]), reverse=True)
(out / "cluster_e_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n")
print(rows[0]["dir"] if rows else "")
PYEOF
)

echo "[cluster-e] #1 Winner: $WINNER_DIR"
if [ -n "$WINNER_DIR" ] && [ -d "$WINNER_DIR" ]; then
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WINNER_DIR" --name "cluster_e_winner_full_o1" \
    --out-dir "$OUT_DIR/di03_full_o1_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 4 --gpus 8 --no-wandb \
    --model-dir "$WINNER_DIR" --name "cluster_e_winner_full_o4" \
    --out-dir "$OUT_DIR/di03_full_o4_winner" \
    --suite-dir "$SUITE_DIR" --kit-dir "$KIT_DIR"
fi

echo "[cluster-e] Stage 4: Syncing results (excluding shards/*) directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/ablation_20261129/herb150m_cluster_e_di435_campaign" \
  --exclude "shards/*" --exclude "*/shards/*" --exclude "di1k/*/shards/*"
echo "OK" > "$WORK_ROOT/campaign.done"
echo "[cluster-e] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
