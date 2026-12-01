#!/usr/bin/env bash
# Cluster B (8x RTX PRO 6000 WS): Herb-150M v1.1.5 Joint 8-GPU Campaign + Official DI 0.3 Kit
# Locked Init (#263): winner_merge_c_dsbm6_w75_cal (ZERO R5 AsymCB) + clean v1.1.4 direct ablations
# Controlled A/B with #227-guarded vela3-fast KD (strictly v45_real_* + repair_triage ONLY!)
# Direct HF Bucket <-> /dev/shm (ZERO testforge-hub relay) + zero-idle .done trap!
set -euo pipefail

WORK_ROOT="/dev/shm/v115_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/stage3_ready" "$DATA_DIR/eval_cal" "$DATA_DIR/data_packs/entity_other_v1" \
         "$DATA_DIR/replay" "$DATA_DIR/init_winner" "$DATA_DIR/base_v114" "$DATA_DIR/vela_kd" "$OUT_DIR"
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

echo "[cluster-b] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  if ! pgrep -f "pip install" >/dev/null 2>&1; then break; fi
  sleep 2
done
if ! "$PY_BIN" -c "import huggingface_hub, transformers, safetensors, pyarrow" 2>/dev/null; then
  "$PY_BIN" -m pip install -q --no-cache-dir "huggingface_hub[hf_xet]>=0.36" transformers safetensors pyarrow datasets scipy pillow accelerate peft
fi
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || echo "$(dirname "$PY_BIN")/hf")"

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
OUT_B="$B/ablation_20261129/herb150m_v115_campaign"

echo "[cluster-b] Stage 0: Direct HF Bucket -> /dev/shm sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$B/research/v115_pilot_20261201/winner_merge_c_dsbm6_w75_cal" "$DATA_DIR/init_winner"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/data_packs/entity_other_v1" "$DATA_DIR/data_packs/entity_other_v1"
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
for f in v11_val_balanced.parquet nli_144_confirmation.parquet v11_ood_cal.parquet amber_gold_val.parquet when2call_pref_val.parquet; do
  "$HF_BIN" buckets cp "$B/eval_cal/$f" "$DATA_DIR/eval_cal/$f"
done
"$HF_BIN" buckets cp "$B/ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_longctx_48000.parquet" "$DATA_DIR/replay/replay_longctx_48000.parquet"

# Stage 0.5: Fast #227-guarded vela3-fast Apache-2.0 KD extraction (strictly v45_real_* + repair_triage ONLY!)
VELA_KD_OUT="$DATA_DIR/vela_kd/v45_repair_triage_vela3_kd.parquet"
VELA_KD_FLAG=""
if [ -f "$REPO_DIR/scripts/extract_vela3_kd_logits.py" ]; then
  echo "[cluster-b] Stage 0.5: Preparing disjoint v45_real (4k) + repair_triage train slice for #227-guarded vela3-fast KD..."
  "$PY_BIN" - << 'PYEOF' || true
import json, random
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

data_dir = Path("/dev/shm/v115_8gpu/data")
# v45 train subset (strictly excluding seed=9115 300-row holdout!)
v45_rows = pq.read_table(data_dir / "stage3_ready/v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet").to_pylist()
idx = list(range(len(v45_rows)))
random.Random(9115).shuffle(idx)
tr_v45 = [v45_rows[i] for i in idx[300:]]
random.Random(115).shuffle(tr_v45)
pq.write_table(pa.Table.from_pylist(tr_v45[:4000]), data_dir / "vela_kd/v45_real_train_4k.parquet")

# repair_triage ONLY from entity_other_v1/train.jsonl (NEVER invoice_matching per #227!)
rt_lines = []
for raw in (data_dir / "data_packs/entity_other_v1/train.jsonl").read_text(encoding="utf-8").splitlines():
    if not raw.strip():
        continue
    r = json.loads(raw)
    wf = str(r.get("workflow") or r.get("source_family") or "").lower()
    if "repair_triage" in wf:
        rt_lines.append(raw)
(data_dir / "vela_kd/repair_triage_train.jsonl").write_text("\n".join(rt_lines) + "\n", encoding="utf-8")
print(f"[vela-kd-prep] v45_train=4000, repair_triage={len(rt_lines)}", flush=True)
PYEOF
  "$HF_BIN" download "vllm-sr/vela3-fast" --local-dir "$DATA_DIR/vela_kd/vela3_fast_repo" || true
  if CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$REPO_DIR/scripts/extract_vela3_kd_logits.py" \
      --inputs "$DATA_DIR/vela_kd/v45_real_train_4k.parquet" "$DATA_DIR/vela_kd/repair_triage_train.jsonl" \
      --output "$VELA_KD_OUT" \
      --model-path "$DATA_DIR/vela_kd/vela3_fast_repo" --dtype bf16 --mode gold_gated_ensemble --min-gold-prob 0.5 \
      > "$OUT_DIR/stage05_vela3_kd.log" 2>&1; then
    if [ -f "$VELA_KD_OUT" ]; then
      VELA_KD_FLAG="--vela-kd-parquet $VELA_KD_OUT"
      echo "[cluster-b] Stage 0.5 #227-guarded vela3-fast KD succeeded: $VELA_KD_OUT"
    fi
  else
    echo "[cluster-b] WARNING: Stage 0.5 vela3-fast KD failed (non-fatal, continuing all 8 arms cleanly); tail:"
    tail -n 10 "$OUT_DIR/stage05_vela3_kd.log" || true
  fi
fi

ARM_RUNNER="$WORK_ROOT/run_v115_cluster_b_arm.py"
echo "[cluster-b] Stage 1: Launching 8 Parallel Joint v1.1.5 Arms across GPUs 0..7 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()

# GPU 0: Joint-F4-S800-LR9e6 (winner init, deep unfrozen >=4, 452k + 2x entity_other_v1, replay-only LwF)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f4_s800_lr9e6 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f4_s800_lr9e6" \
  --freeze-below-layer 4 --max-steps 800 --entity-mult 2 --encoder-lr 9e-6 --beta-lwf 0.8 --perm-weight 0.35 --seed 1151 \
  > "$OUT_DIR/joint_f4_s800_lr9e6.log" 2>&1 &
PIDS+=($!)

# GPU 1: Joint-F6-S800-LR9e6 (winner init, mid unfrozen >=6, tighter anchor preservation)
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f6_s800_lr9e6 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f6_s800_lr9e6" \
  --freeze-below-layer 6 --max-steps 800 --entity-mult 2 --encoder-lr 9e-6 --beta-lwf 0.9 --perm-weight 0.35 --seed 1152 \
  > "$OUT_DIR/joint_f6_s800_lr9e6.log" 2>&1 &
PIDS+=($!)

# GPU 2: Joint-F4-S1100-LR11e6 (winner init, longer horizon + stronger knowledge uplift)
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f4_s1100_lr11e6 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f4_s1100_lr11e6" \
  --freeze-below-layer 4 --max-steps 1100 --entity-mult 2 --encoder-lr 1.1e-5 --beta-lwf 0.7 --perm-weight 0.35 --seed 1153 \
  > "$OUT_DIR/joint_f4_s1100_lr11e6.log" 2>&1 &
PIDS+=($!)

# GPU 3: Joint-F4-S900-VelaKD (winner init + #227-guarded vela3-fast KD on v45_real_* & repair_triage ONLY!)
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f4_s900_velakd --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f4_s900_velakd" \
  $VELA_KD_FLAG \
  --freeze-below-layer 4 --max-steps 900 --entity-mult 2 --encoder-lr 9e-6 --beta-lwf 0.85 --perm-weight 0.35 --seed 1154 \
  > "$OUT_DIR/joint_f4_s900_velakd.log" 2>&1 &
PIDS+=($!)

# GPU 4: Direct-from-v114-F4-S1000 (clean ablation starting from base v1.1.4 to avoid repair_triage other_fp drift)
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name direct_v114_f4_s1000 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/base_v114" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/direct_v114_f4_s1000" \
  --freeze-below-layer 4 --max-steps 1000 --entity-mult 2 --encoder-lr 1.0e-5 --beta-lwf 0.8 --perm-weight 0.35 --seed 1155 \
  > "$OUT_DIR/direct_v114_f4_s1000.log" 2>&1 &
PIDS+=($!)

# GPU 5: LongCtx-8K-F6-S700 (8192 max_seq_len long-context headroom)
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f6_8k_s700 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f6_8k_s700" \
  --freeze-below-layer 6 --max-steps 700 --max-seq-len 8192 --entity-mult 2 --encoder-lr 8e-6 --beta-lwf 1.0 --perm-weight 0.35 --seed 1156 \
  > "$OUT_DIR/joint_f6_8k_s700.log" 2>&1 &
PIDS+=($!)

# GPU 6: High-Perm-Ent1x-F4-S900 (entity_mult=1 + perm=0.50 specifically targeting repair_triage other_fp < 10%)
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name joint_f4_perm50_ent1x_s900 --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/init_winner" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/joint_f4_perm50_ent1x_s900" \
  --freeze-below-layer 4 --max-steps 900 --entity-mult 1 --encoder-lr 9e-6 --beta-lwf 0.85 --perm-weight 0.50 --seed 1157 \
  > "$OUT_DIR/joint_f4_perm50_ent1x_s900.log" 2>&1 &
PIDS+=($!)

# GPU 7: Direct-from-v114-F6-S900-VelaKD (clean v1.1.4 ablation + #227-guarded vela3-fast KD)
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$ARM_RUNNER" \
  --arm-name direct_v114_f6_s900_velakd --data-dir "$DATA_DIR" --init-dir "$DATA_DIR/base_v114" \
  --anchor-dir "$DATA_DIR/base_v114" --out-dir "$OUT_DIR/direct_v114_f6_s900_velakd" \
  $VELA_KD_FLAG \
  --freeze-below-layer 6 --max-steps 900 --entity-mult 2 --encoder-lr 9e-6 --beta-lwf 0.9 --perm-weight 0.35 --seed 1158 \
  > "$OUT_DIR/direct_v114_f6_s900_velakd.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-b] WARNING: GPU $idx arm exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[cluster-b] Stage 2: Grading all raw + DSBM candidates via grade_v115_candidate.py (parallel across 8 GPUs)..."
INC_JSON="$OUT_DIR/incumbent_v114_baseline.json"
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$REPO_DIR/scripts/grade_v115_candidate.py" \
  --incumbent "$DATA_DIR/base_v114" --incumbent-rev "" --baseline-only \
  --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
  --stage3-ready-dir "$DATA_DIR/stage3_ready" \
  --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
  --out "$INC_JSON"

CAND_LIST=()
for arm_dir in "$OUT_DIR"/joint_* "$OUT_DIR"/direct_*; do
  [ -d "$arm_dir/raw" ] && CAND_LIST+=("$arm_dir/raw")
  for b in dsbm6_w75 dsbm6_w85; do
    [ -d "$arm_dir/$b" ] && CAND_LIST+=("$arm_dir/$b")
  done
done
# Also include the init winner itself for direct head-to-head comparison!
CAND_LIST+=("$DATA_DIR/init_winner")

mkdir -p "$OUT_DIR/grades"
GPUS=8
for i in "${!CAND_LIST[@]}"; do
  gpu=$((i % GPUS))
  cdir="${CAND_LIST[$i]}"
  tag="$(basename "$(dirname "$cdir")")_$(basename "$cdir")"
  CUDA_VISIBLE_DEVICES=$gpu "$PY_BIN" "$REPO_DIR/scripts/grade_v115_candidate.py" \
    --candidate "$cdir" --incumbent-json "$INC_JSON" \
    --entity-other-sealed "$DATA_DIR/data_packs/entity_other_v1/eval_sealed.jsonl" \
    --stage3-ready-dir "$DATA_DIR/stage3_ready" \
    --v11-val "$DATA_DIR/eval_cal/v11_val_balanced.parquet" \
    --out "$OUT_DIR/grades/${tag}.json" \
    --markdown-out "$OUT_DIR/grades/${tag}.md" > "$OUT_DIR/grades/${tag}.log" 2>&1 &
  if [ $(((i + 1) % GPUS)) -eq 0 ]; then wait; fi
done
wait

echo "[cluster-b] Stage 3: Selecting #1 GO Winner & Running Official 8-GPU DI 0.3 Kit (run_di03_8gpu_official.py)..."
WINNER_DIR=$("$PY_BIN" - << 'PYEOF'
import json
from pathlib import Path
grades_dir = Path("/dev/shm/v115_8gpu/out/grades")
ranked = []
for p in sorted(grades_dir.glob("*.json")):
    d = json.loads(p.read_text())
    passed = bool(d.get("passed") or d.get("verdict") == "GO" or (d.get("gates") or {}).get("all_passed"))
    cm = d.get("candidate") or d.get("candidate_metrics") or d.get("metrics") or {}
    h2 = float((cm.get("h2_knowledge") or cm.get("h2_holdout") or {}).get("macro_acc", 0.0))
    ent_block = cm.get("entity_other_v1") or {}
    ent = float(ent_block.get("decisive_pair_acc", ent_block.get("overall_acc", 0.0)))
    rt_fp = float(((ent_block.get("by_workflow") or {}).get("repair_triage") or {}).get("other_fp_rate", 0.0))
    v11 = float((cm.get("v11_val") or {}).get("acc", 0.0))
    fp_pen = max(0.0, rt_fp - 0.10) * 1.5
    score = (10.0 if passed else 0.0) + h2 + ent + 0.5 * v11 - fp_pen
    cand_dir = d.get("candidate_ref") or d.get("candidate_dir") or ""
    ranked.append((score, passed, p.stem, cand_dir, h2, ent, v11, rt_fp))
ranked.sort(reverse=True)
summary = [
    {"rank": i + 1, "score": round(r[0], 4), "go": r[1], "tag": r[2], "dir": r[3], "h2": round(r[4], 4), "ent": round(r[5], 4), "v11": round(r[6], 4), "rt_other_fp": round(r[7], 4)}
    for i, r in enumerate(ranked)
]
Path("/dev/shm/v115_8gpu/out/cluster_b_leaderboard.json").write_text(json.dumps(summary, indent=2) + "\n")
print(ranked[0][3] if ranked and ranked[0][3] else "/dev/shm/v115_8gpu/data/init_winner")
PYEOF
)
echo "[cluster-b] Selected Winner for Official 8-GPU DI 0.3: $WINNER_DIR"

# Sync training + grading outputs BEFORE DI 0.3 so all checkpoints & grades are already safe in HF Bucket!
echo "[cluster-b] Stage 3a: Intermediate HF Bucket sync (trained arms + grades + leaderboard)..."
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B" --exclude "**/shards/**" --exclude "**/step_*"

# Stage 3b: Official 8-GPU Decision Index 0.3 Kit (apolinario/decision-index)
KIT_DIR="$WORK_ROOT/decision-index"
SUITE_DIR="$KIT_DIR/suite-0.3"
if [ -f "$REPO_DIR/scripts/run_di03_8gpu_official.py" ]; then
  echo "[cluster-b] Stage 3b: Cloning apolinario/decision-index & building suite-0.3..."
  if [ ! -d "$KIT_DIR/.git" ]; then
    git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR" || true
  fi
  if [ -d "$KIT_DIR/.git" ]; then
    KIT_COMMIT="$(git -C "$KIT_DIR" rev-parse HEAD)"
    "$PY_BIN" -m pip install -q -e "$KIT_DIR[rebuild]" || "$PY_BIN" -m pip install -q -e "$KIT_DIR" || true
    if [ ! -d "$SUITE_DIR" ]; then
      (
        cd "$KIT_DIR"
        HF_HUB_DISABLE_XET=1 "$PY_BIN" -m decision_index suite rebuild --work work
        "$PY_BIN" -m decision_index suite import \
          --rows work/artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz \
          --added-rows work/artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz \
          --gsm8k-rows work/artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz
      ) || echo "[cluster-b] WARNING: decision-index suite rebuild failed"
    fi
    if [ -d "$SUITE_DIR" ]; then
      echo "[cluster-b] Running official 8-GPU Decision Index 0.3 on $WINNER_DIR (kit=$KIT_COMMIT)..."
      "$PY_BIN" "$REPO_DIR/scripts/run_di03_8gpu_official.py" \
        --suite-dir "$SUITE_DIR" \
        --kit-dir "$KIT_DIR" \
        --out-dir "$OUT_DIR/di03_official_winner" \
        --model "$WINNER_DIR" \
        --revision "0000000000000000000000000000000000000000" \
        --release-tag "v1.1.5-rc1" \
        --gpus 8 --orders 1 \
        --hardware "8x NVIDIA RTX PRO 6000 WS (sharded 1 GPU/process)" \
        --kit-commit "$KIT_COMMIT" \
        > "$OUT_DIR/di03_official_winner.log" 2>&1 || echo "[cluster-b] WARNING: run_di03_8gpu_official.py exited non-zero"
    fi
  fi
fi

echo "[cluster-b] Stage 4: Final Direct Vast -> HF Bucket sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B" --exclude "**/shards/**" --exclude "**/step_*"
if [ "$FAILS" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS" > "$WORK_ROOT/campaign.done"
fi
echo "[cluster-b] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
