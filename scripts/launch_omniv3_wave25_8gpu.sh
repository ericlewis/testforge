#!/usr/bin/env bash
# Cluster F (8x RTX PRO 6000 S): Wave 2.5 Backbone-Through Symmetric InfoNCE + Top-K LwF Campaign (#412/#414/#429)
# - Precomputes shared 16k positive (SigLIP2 patches, frozen UltraBERT L24 text emb) cache ONCE (~60s)
# - GPUs 0..3: ContextVar-Gated ModalityLoRA (0.000000 text diff!) + InfoNCE Stage 0.5 + Stage 2 Anchor
# - GPUs 4..7: Top-K Unfrozen UltraBERT (top 6/12 layers + v1.1.4 text LwF anchor) + InfoNCE
# - Stage 2: Parallel 8-GPU in-box vision_ood_gate.py (9e540f6) + eval_omni_realworld_demo.py (174fb8b)!
set -euo pipefail

WORK_ROOT="/dev/shm/omniv3_wave25_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/base_v114" "$DATA_DIR/omni_v21" "$DATA_DIR/omniv3_vision_wave2" \
         "$DATA_DIR/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/cluster_a_winner" "$OUT_DIR"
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
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR/scripts:$REPO_DIR"

echo "[wave25-8gpu] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
echo "[wave25-8gpu] Stage 0: Syncing models + omniv3_vision_wave2 + sealed box into /dev/shm..."
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave2"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
"$HF_BIN" buckets cp "$B/research/omni_v3_8gpu_campaign/armA_gated_lora_r64/omni_v3_trainable.safetensors" "$DATA_DIR/cluster_a_winner/omni_v3_trainable.safetensors"
"$HF_BIN" download ericlewis/ultravbert-base-mit --local-dir "$WORK_ROOT/ultravbert_mit" --include "*.safetensors" "config.json"

TRAINER="$REPO_DIR/scripts/train_omni_v3_wave25_infonce.py"
BOX_MAN="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
CACHE_PT="$WORK_ROOT/infonce_cache.pt"

if [ ! -f "$CACHE_PT" ]; then
  echo "[wave25-8gpu] Stage 0.25: Precomputing shared 16k InfoNCE cache on GPU 0..."
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
    --precompute-cache-only --local-dir "$DATA_DIR" \
    --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
    --out-dir "$OUT_DIR" --infonce-cache "$CACHE_PT" --infonce-cache-max 16000
fi

echo "[wave25-8gpu] Stage 1: Launching 8 Parallel Wave 2.5 InfoNCE Arms (4x LoRA + 4x Top-K LwF) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
ARMS=(
  "w25_lora_r64_ince800"
  "w25_lora_r64_ince1200_hi256"
  "w25_cont_r64_ince800"
  "w25_uvb_r64_ince1000"
  "w25_topk6_ince800_lwf"
  "w25_topk12_ince800_lwf"
  "w25_topk6_ince1200_hi256"
  "w25_topk12_ince1200_vismax"
)

# GPU 0: Gated LoRA r=64, 800 InfoNCE + 1400 Joint (w=0.30)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_lora_r64_ince800" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --stage05-steps 800 --stage2-steps 1400 --infonce-stage2-weight 0.30 --seed 5001 \
  > "$OUT_DIR/w25_lora_r64_ince800.log" 2>&1 &
PIDS+=($!)

# GPU 1: Gated LoRA r=64, 1200 InfoNCE + 1400 Joint (w=0.35), hi_res=256, noul_boost=1.3
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_lora_r64_ince1200_hi256" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --highres-image-tokens 256 --noul-boost 1.3 \
  --stage05-steps 1200 --stage2-steps 1400 --infonce-stage2-weight 0.35 --seed 5002 \
  > "$OUT_DIR/w25_lora_r64_ince1200_hi256.log" 2>&1 &
PIDS+=($!)

# GPU 2: Cluster A Audio/AV warm-start + fresh vision_projector + 800 InfoNCE + 1400 Joint
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_cont_r64_ince800" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --init-omni-v3-ckpt "$DATA_DIR/cluster_a_winner/omni_v3_trainable.safetensors" \
  --lora-rank 64 --lora-alpha 64 --stage05-steps 800 --stage2-steps 1400 --infonce-stage2-weight 0.30 --seed 5003 \
  > "$OUT_DIR/w25_cont_r64_ince800.log" 2>&1 &
PIDS+=($!)

# GPU 3: UltraVBERT GPU-SVD warm-start r=64 + 1000 InfoNCE + 1400 Joint (box_weight=0.22)
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$TRAINER" \
  --arm ultravbert_warmstart --ultravbert-dir "$WORK_ROOT/ultravbert_mit" \
  --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_uvb_r64_ince1000" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --box-weight 0.22 \
  --stage05-steps 1000 --stage2-steps 1400 --infonce-stage2-weight 0.30 --seed 5004 \
  > "$OUT_DIR/w25_uvb_r64_ince1000.log" 2>&1 &
PIDS+=($!)

# GPU 4: Top-6 Unfrozen UltraBERT + Text LwF + 800 InfoNCE + 1200 Joint
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER" \
  --arm topk_unfrozen --unfreeze-top-k 6 --text-lwf-weight 1.0 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_topk6_ince800_lwf" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --stage05-steps 800 --stage2-steps 1200 --infonce-stage2-weight 0.30 --seed 5005 \
  > "$OUT_DIR/w25_topk6_ince800_lwf.log" 2>&1 &
PIDS+=($!)

# GPU 5: Top-12 Unfrozen UltraBERT + Text LwF + 800 InfoNCE + 1200 Joint
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$TRAINER" \
  --arm topk_unfrozen --unfreeze-top-k 12 --text-lwf-weight 1.0 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_topk12_ince800_lwf" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --stage05-steps 800 --stage2-steps 1200 --infonce-stage2-weight 0.35 --seed 5006 \
  > "$OUT_DIR/w25_topk12_ince800_lwf.log" 2>&1 &
PIDS+=($!)

# GPU 6: Top-6 Unfrozen UltraBERT + Text LwF + 1200 InfoNCE + 1400 Joint, hi_res=256
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$TRAINER" \
  --arm topk_unfrozen --unfreeze-top-k 6 --text-lwf-weight 1.5 --highres-image-tokens 256 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_topk6_ince1200_hi256" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --stage05-steps 1200 --stage2-steps 1400 --infonce-stage2-weight 0.30 --seed 5007 \
  > "$OUT_DIR/w25_topk6_ince1200_hi256.log" 2>&1 &
PIDS+=($!)

# GPU 7: Top-12 Unfrozen UltraBERT + Text LwF + 1200 InfoNCE + 1400 Joint, noul_boost=1.4
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$TRAINER" \
  --arm topk_unfrozen --unfreeze-top-k 12 --text-lwf-weight 1.0 --noul-boost 1.4 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$DATA_DIR/omniv3_vision_wave2" \
  --out-dir "$OUT_DIR/w25_topk12_ince1200_vismax" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --stage05-steps 1200 --stage2-steps 1400 --infonce-stage2-weight 0.35 --seed 5008 \
  > "$OUT_DIR/w25_topk12_ince1200_vismax.log" 2>&1 &
PIDS+=($!)

for idx in "${!PIDS[@]}"; do
  wait "${PIDS[$idx]}" || echo "[wave25-8gpu] WARNING: GPU $idx arm exited non-zero!"
done

echo "[wave25-8gpu] Stage 2: Parallel 8-GPU Vision OOD Gate (9e540f6) + Real-World Demo Card (174fb8b)..."
EPIDS=()
for idx in "${!ARMS[@]}"; do
  arm="${ARMS[$idx]}"
  adir="$OUT_DIR/$arm"
  [ -f "$adir/omni_v3_trainable.safetensors" ] || continue
  (
    CUDA_VISIBLE_DEVICES=$idx "$PY_BIN" -m testforge.eval.vision_ood_gate \
      --model "$adir" --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
      --out "$adir/vision_ood_gate.json" --markdown-out "$adir/vision_ood_gate.md" \
      > "$adir/vision_ood_gate.log" 2>&1 || true
    if [ -f "$REPO_DIR/scripts/eval_omni_realworld_demo.py" ]; then
      CUDA_VISIBLE_DEVICES=$idx "$PY_BIN" "$REPO_DIR/scripts/eval_omni_realworld_demo.py" \
        --candidate "$adir" --baseline "$DATA_DIR/omni_v21" \
        --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
        --out "$adir/realworld_demo_card.json" --markdown-out "$adir/realworld_demo_card.md" \
        > "$adir/realworld_demo_card.log" 2>&1 || true
    fi
  ) &
  EPIDS+=($!)
done
for pid in "${EPIDS[@]}"; do wait "$pid" || true; done

echo "[wave25-8gpu] Stage 3: Syncing Wave 2.5 results directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/omni_v3_wave25_infonce_8gpu_campaign" \
  --exclude "shards/*" --exclude "*/shards/*"
echo "OK" > "$WORK_ROOT/campaign.done"
echo "[wave25-8gpu] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
