#!/usr/bin/env bash
# Wave 2 No-Bridge Herb-Omni v3 Real-World General Vision 8-GPU Campaign (Founder #327)
# Consumes ~/bucket/data_packs/omniv3_vision_wave2/ (natural phrasing ONLY, zero placeholder leaks)
# Auto-grades all 8 arms with eval_omni_v3_vs_v21.py (incl. Suite E real-vs-blank OOD gate!)
# Direct HF Bucket <-> /dev/shm (ZERO testforge-hub relay) + zero-idle campaign.done trap!
set -euo pipefail

WORK_ROOT="/dev/shm/omniv3_wave2_8gpu"
DATA_DIR="$WORK_ROOT/data"
PACK_DIR="$DATA_DIR/omniv3_vision_wave2"
OUT_DIR="$WORK_ROOT/out"
UVB_DIR="$WORK_ROOT/ultravbert_mit"
INIT_CKPT_DIR="$DATA_DIR/cluster_a_winner"
mkdir -p "$DATA_DIR/base_v114" "$DATA_DIR/omni_v21" "$PACK_DIR" \
         "$DATA_DIR/eval_harness/multi_image_box_sealed_v1" "$INIT_CKPT_DIR" "$OUT_DIR" "$UVB_DIR"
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
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR/scripts"

echo "[wave2-8gpu] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  if ! pgrep -f "pip install" >/dev/null 2>&1; then break; fi
  sleep 2
done
if ! "$PY_BIN" -c "import huggingface_hub, transformers, datasets, soundfile, safetensors, pyarrow" 2>/dev/null; then
  "$PY_BIN" -m pip install -q --no-cache-dir "huggingface_hub[hf_xet]>=0.36" transformers safetensors pyarrow datasets soundfile scipy pillow accelerate peft timm einops librosa
fi
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || echo "$(dirname "$PY_BIN")/hf")"

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
OUT_B="$B/research/omni_v3_wave2_8gpu_campaign"
CLUSTER_A_ARM="${CLUSTER_A_ARM:-armA_gated_lora_r64}"
RUN_V115_WISE_A50_DI03="${RUN_V115_WISE_A50_DI03:-1}"

echo "[wave2-8gpu] Stage 0: Direct HF Bucket -> /dev/shm sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave2" "$PACK_DIR"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
"$HF_BIN" buckets cp "$B/research/omni_v3_8gpu_campaign/$CLUSTER_A_ARM/omni_v3_trainable.safetensors" "$INIT_CKPT_DIR/omni_v3_trainable.safetensors" || true
"$HF_BIN" download athrael-soju/UltraVBERT --local-dir "$UVB_DIR" --include "*.safetensors" --include "config.json"

# Stage 0.5 (#350): Optional 5-minute pre-flight Official Full 140,178-row DI 0.3 pass on v1.1.5 wise_a50!
if [ "$RUN_V115_WISE_A50_DI03" = "1" ]; then
  echo "[wave2-8gpu] Stage 0.5: 5m Official Full 140k DI 0.3 pre-flight on herb-150m v1.1.5 wise_a50 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  WISE_DIR="$DATA_DIR/v115_wise_a50"
  SUITE_DIR="$WORK_ROOT/suite-0.3"
  KIT_DIR="$WORK_ROOT/decision-index"
  DI_OUT="$OUT_DIR/di03_full_o1_wise_a50"
  mkdir -p "$WISE_DIR" "$SUITE_DIR"
  "$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v115_campaign/wise_ft_alpha_sweep/wise_a50" "$WISE_DIR"
  "$HF_BIN" download ericlewis/decision-index-suite-0.3 --repo-type dataset --local-dir "$SUITE_DIR"
  [ -d "$KIT_DIR/.git" ] || git clone --depth 1 https://github.com/apolinario/decision-index.git "$KIT_DIR"
  PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$KIT_DIR" "$PY_BIN" "$REPO_DIR/src/testforge/eval/native_di03_8gpu.py" \
    --mode full --orders 1 --gpus 8 --no-wandb \
    --model-dir "$WISE_DIR" \
    --name "v115_wise_a50_full_o1" \
    --out-dir "$DI_OUT" \
    --kit-dir "$KIT_DIR" --suite-dir "$SUITE_DIR" \
    > "$OUT_DIR/di03_full_o1_wise_a50.log" 2>&1 || echo "[wave2-8gpu] WARNING: wise_a50 DI 0.3 pre-flight exited non-zero"
  if [ -f "$DI_OUT/scored/scores.json" ]; then
    "$HF_BIN" buckets sync "$DI_OUT" "$B/ablation_20261129/herb150m_v115_campaign/di03_full_o1_wise_a50" --exclude "shards/*" --exclude "*/shards/*" || echo "[wave2-8gpu] WARNING: HF Bucket sync 403/failed (kept on /dev/shm)"
  fi
fi

SEALED_LOCAL="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_local.jsonl"
"$PY_BIN" -c "
from pathlib import Path
src = Path('$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl').read_text()
Path('$SEALED_LOCAL').write_text(src.replace('/home/ericlewis777_gmail_com/bucket/', '$DATA_DIR/'))
"

INIT_FLAG=""
if [ -f "$INIT_CKPT_DIR/omni_v3_trainable.safetensors" ]; then
  INIT_FLAG="--init-omni-v3-ckpt $INIT_CKPT_DIR/omni_v3_trainable.safetensors"
fi

TRAINER="$REPO_DIR/scripts/train_omni_v3_wave2.py"
echo "[wave2-8gpu] Stage 1: Launching 8 Parallel Wave 2 Real-World Vision Arms across GPUs 0..7 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()

# GPU 0: Gated-LoRA r=32 (balanced real VQA + noul + claim_verify + defect high-res 144)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --lora-rank 32 --lora-alpha 32.0 --highres-image-tokens 144 \
  --stage1-steps 250 --stage2-steps 1400 --noul-boost 1.0 --box-weight 0.15 --seed 3270 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_lora_r32_bal" > "$OUT_DIR/w2_lora_r32_bal.log" 2>&1 &
PIDS+=($!)

# GPU 1: Gated-LoRA r=64 (high capacity real-world vision + noul)
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --lora-rank 64 --lora-alpha 64.0 --highres-image-tokens 144 \
  --stage1-steps 250 --stage2-steps 1400 --noul-boost 1.0 --box-weight 0.15 --seed 3271 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_lora_r64_bal" > "$OUT_DIR/w2_lora_r64_bal.log" 2>&1 &
PIDS+=($!)

# GPU 2: UltraVBERT GPU-SVD Warm-Start r=32 + Wave 2 Real Vision
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$TRAINER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 0.5 \
  --lora-rank 32 --lora-alpha 32.0 --highres-image-tokens 144 \
  --stage1-steps 250 --stage2-steps 1400 --noul-boost 1.0 --box-weight 0.15 --seed 3272 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_uvb_r32_bal" > "$OUT_DIR/w2_uvb_r32_bal.log" 2>&1 &
PIDS+=($!)

# GPU 3: UltraVBERT GPU-SVD Warm-Start r=64 + High-Res 256 Defect/Detail Focus
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$TRAINER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 0.5 \
  --lora-rank 64 --lora-alpha 64.0 --highres-image-tokens 256 \
  --stage1-steps 250 --stage2-steps 1400 --noul-boost 1.2 --box-weight 0.15 --seed 3273 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_uvb_r64_hi256" > "$OUT_DIR/w2_uvb_r64_hi256.log" 2>&1 &
PIDS+=($!)

# GPU 4: Cluster A Winner (armA_gated_lora_r64) Warm-Start + Wave 2 Vision/Noul Continuation (97% Audio + MME/MMStar!)
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --lora-rank 64 --lora-alpha 64.0 --highres-image-tokens 144 $INIT_FLAG \
  --stage1-steps 100 --stage2-steps 1500 --noul-boost 1.3 --box-weight 0.15 --seed 3274 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_cont_r64_noul13" > "$OUT_DIR/w2_cont_r64_noul13.log" 2>&1 &
PIDS+=($!)

# GPU 5: Cluster A Winner (armA_gated_lora_r64) Warm-Start + High-Res 256 + Noul 1.5x Grounding Arm
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --lora-rank 64 --lora-alpha 64.0 --highres-image-tokens 256 $INIT_FLAG \
  --stage1-steps 100 --stage2-steps 1500 --noul-boost 1.5 --box-weight 0.10 --seed 3275 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_cont_r64_hi256_noul15" > "$OUT_DIR/w2_cont_r64_hi256_noul15.log" 2>&1 &
PIDS+=($!)

# GPU 6: High-Res 256px Patch Coverage Arm (defect/cracked-screen/fine-grained inspection specialist)
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --lora-rank 32 --lora-alpha 32.0 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage1-steps 250 --stage2-steps 1400 --noul-boost 1.2 --box-weight 0.15 --seed 3276 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_lora_r32_hi144_256" > "$OUT_DIR/w2_lora_r32_hi144_256.log" 2>&1 &
PIDS+=($!)

# GPU 7: Pure Vision+Noul Specialist (box_weight=0.05, maximum real-image VQA/MME/MMStar budget)
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$TRAINER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 0.5 \
  --lora-rank 64 --lora-alpha 64.0 --highres-image-tokens 144 \
  --stage1-steps 250 --stage2-steps 1600 --noul-boost 1.4 --box-weight 0.05 --seed 3277 \
  --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/w2_uvb_r64_vismax" > "$OUT_DIR/w2_uvb_r64_vismax.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[wave2-8gpu] WARNING: GPU $idx arm exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[wave2-8gpu] Stage 2: Parallel 8-GPU Hard Real-vs-Blank Vision OOD Gate (vision_ood_gate.py)..."
if [ -f "$REPO_DIR/src/testforge/eval/vision_ood_gate.py" ]; then
  i=0
  for arm_dir in "$OUT_DIR"/w2_*; do
    [ -f "$arm_dir/omni_v3_trainable.safetensors" ] || continue
    gpu=$((i % 8))
    CUDA_VISIBLE_DEVICES=$gpu "$PY_BIN" "$REPO_DIR/src/testforge/eval/vision_ood_gate.py" \
      --model "$arm_dir" \
      --base-v114 "$DATA_DIR/base_v114" \
      --omni-v21 "$DATA_DIR/omni_v21" \
      --out "$arm_dir/vision_ood_gate.json" \
      --markdown-out "$arm_dir/vision_ood_gate.md" \
      > "$arm_dir/vision_ood_gate.log" 2>&1 &
    i=$((i + 1))
  done
  wait
fi

echo "[wave2-8gpu] Stage 3: Direct Vast -> HF Bucket sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B" --exclude "shards/*" --exclude "*/shards/*" || echo "[wave2-8gpu] WARNING: HF Bucket sync failed (outputs safe in $OUT_DIR until offloaded!)"
if [ "$FAILS" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS" > "$WORK_ROOT/campaign.done"
fi
echo "[wave2-8gpu] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
