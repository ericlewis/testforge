#!/usr/bin/env bash
# Cluster A (8x RTX PRO 6000 S): No-Bridge Herb-Omni v3 Multi-Arm 8-GPU Campaign
# Direct HF Bucket <-> /dev/shm (ZERO testforge-hub relay) + zero-idle .done trap!
set -euo pipefail

WORK_ROOT="/dev/shm/omniv3_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
UVB_DIR="$WORK_ROOT/ultravbert_mit"
mkdir -p "$DATA_DIR/base_v114" "$DATA_DIR/omni_v21" "$DATA_DIR/stage3_ready" "$DATA_DIR/eval_cal" \
         "$DATA_DIR/eval_harness/multi_image_box_sealed_v1" "$OUT_DIR" "$UVB_DIR"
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

echo "[cluster-a] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  if ! pgrep -f "pip install" >/dev/null 2>&1; then break; fi
  sleep 2
done
[ -x "$HF_BIN" ] || HF_BIN="$(command -v hf || echo /venv/main/bin/hf)"
if ! "$PY_BIN" -c "import huggingface_hub, transformers, datasets, soundfile, safetensors, pyarrow" 2>/dev/null; then
  "$PY_BIN" -m pip install -q --no-cache-dir "huggingface_hub[hf_xet]>=0.36" transformers safetensors pyarrow datasets soundfile scipy pillow accelerate peft timm einops librosa
fi
[ -x "$HF_BIN" ] || HF_BIN="$(dirname "$PY_BIN")/hf"

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
OUT_B="$B/research/omni_v3_8gpu_campaign"

echo "[cluster-a] Stage 0: Syncing base weights, datasets & sealed box eval to /dev/shm at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
for f in v26_knowledge_arts_120k_karpo_kd.parquet v38_pyexec_32k_karpo_kd.parquet v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet; do
  "$HF_BIN" buckets cp "$B/stage3_ready/$f" "$DATA_DIR/stage3_ready/$f"
done
"$HF_BIN" buckets cp "$B/eval_cal/v11_val_balanced.parquet" "$DATA_DIR/eval_cal/v11_val_balanced.parquet"

echo "[cluster-a] Downloading athrael-soju/UltraVBERT (MIT) for Arm C SVD Modality-LoRA warm-start..."
"$HF_BIN" download athrael-soju/UltraVBERT --local-dir "$UVB_DIR" --include "*.safetensors" --include "config.json"

# Pre-warm HF datasets cache once (single process) so all 8 parallel GPUs read from local /dev/shm cache!
echo "[cluster-a] Pre-warming A-OKVQA & ESC-50 caches into $HF_HOME..."
"$PY_BIN" -c '
from datasets import load_dataset, Audio
load_dataset("HuggingFaceM4/A-OKVQA", split="train")
load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
print("DATASETS_PREWARMED_OK", flush=True)
'

# Rewrite sealed manifest bucket paths to point directly at local /dev/shm copy!
SEALED_LOCAL="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_local.jsonl"
"$PY_BIN" -c "
from pathlib import Path
src = Path('$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl').read_text()
Path('$SEALED_LOCAL').write_text(src.replace('/home/ericlewis777_gmail_com/bucket/', '$DATA_DIR/'))
"

RUNNER="$WORK_ROOT/run_omni_v3_spark_gpu.py"
echo "[cluster-a] Stage 1: Launching 8 Parallel Omni v3 Arms across GPUs 0..7 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()

# GPU 0: Arm A — Canonical ContextVar Gated LoRA (r=32, alpha=32, 0.000000 text diff)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$RUNNER" \
  --arm gated_lora --lora-rank 32 --lora-alpha 32.0 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261201 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armA_gated_lora_r32" > "$OUT_DIR/armA_gated_lora_r32.log" 2>&1 &
PIDS+=($!)

# GPU 1: Arm B — Full Unfreeze + 40% stage3_ready text replay + replay-only LwF (beta=0.8)
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$RUNNER" \
  --arm full_unfreeze --lwf-beta 0.8 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261202 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armB_full_unfreeze_lwf08" > "$OUT_DIR/armB_full_unfreeze_lwf08.log" 2>&1 &
PIDS+=($!)

# GPU 2: Arm C — UltraVBERT (MIT) SVD Modality-LoRA Warm-Start (r=32, scale=0.5, 0.000000 text diff + Dasheng)
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$RUNNER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 0.5 \
  --lora-rank 32 --lora-alpha 32.0 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261203 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armC_ultravbert_svd_r32_s05" > "$OUT_DIR/armC_ultravbert_svd_r32_s05.log" 2>&1 &
PIDS+=($!)

# GPU 3: Arm C2 — UltraVBERT (MIT) SVD Modality-LoRA Warm-Start (r=64, scale=1.0, 0.000000 text diff + Dasheng)
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$RUNNER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 1.0 \
  --lora-rank 64 --lora-alpha 64.0 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261204 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armC2_ultravbert_svd_r64_s10" > "$OUT_DIR/armC2_ultravbert_svd_r64_s10.log" 2>&1 &
PIDS+=($!)

# GPU 4: Arm A-r64 — High-Rank Gated LoRA (r=64, alpha=64, 0.000000 text diff)
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$RUNNER" \
  --arm gated_lora --lora-rank 64 --lora-alpha 64.0 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261205 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armA_gated_lora_r64" > "$OUT_DIR/armA_gated_lora_r64.log" 2>&1 &
PIDS+=($!)

# GPU 5: Arm A-BoxHeavy — Gated LoRA (r=32, 50% multi-image box, #175 full-bidirectional SpatialBoxHeadV3)
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$RUNNER" \
  --arm gated_lora --lora-rank 32 --lora-alpha 32.0 --box-weight 0.50 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261206 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armA_gated_lora_box50" > "$OUT_DIR/armA_gated_lora_box50.log" 2>&1 &
PIDS+=($!)

# GPU 6: Arm B-Freeze4 — Partial Unfreeze (freeze<4) + 40% text replay + LwF (beta=1.0)
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$RUNNER" \
  --arm full_unfreeze --freeze-below-layer 4 --lwf-beta 1.0 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261207 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armB_freeze4_lwf10" > "$OUT_DIR/armB_freeze4_lwf10.log" 2>&1 &
PIDS+=($!)

# GPU 7: Arm C-BoxHeavy — UltraVBERT SVD Warm-Start (r=32, 50% multi-image box, #175 full-bidirectional)
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$RUNNER" \
  --arm ultravbert_warmstart --ultravbert-dir "$UVB_DIR" --ultravbert-init-scale 0.5 \
  --lora-rank 32 --lora-alpha 32.0 --box-weight 0.50 --aok-train-max 12000 \
  --stage1-steps 300 --stage2-steps 900 --grad-accum 4 --seed 20261208 \
  --local-dir "$DATA_DIR" --sealed-box-manifest "$SEALED_LOCAL" \
  --out-dir "$OUT_DIR/armC_ultravbert_box50" > "$OUT_DIR/armC_ultravbert_box50.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-a] WARNING: GPU $idx arm exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done

echo "[cluster-a] Stage 2: Building comparison summary JSON (fails=$FAILS)..."
"$PY_BIN" - << 'PYEOF'
import json
from pathlib import Path
out = Path("/dev/shm/omniv3_8gpu/out")
summary = {}
for rep in sorted(out.glob("*/omni_v3_pilot_report.json")):
    d = json.loads(rep.read_text())
    summary[rep.parent.name] = {
        "arm": d.get("arm"),
        "ultravbert_lora_init": d.get("ultravbert_lora_init"),
        "text_zero_diff_check": d.get("text_zero_diff_check"),
        "final_mm": d.get("final_mm"),
        "final_box_sealed_v1": d.get("final_box_sealed_v1"),
        "total_elapsed_s": d.get("total_elapsed_s"),
    }
(out / "cluster_a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2), flush=True)
PYEOF

echo "[cluster-a] Stage 3: Direct Vast -> HF Bucket sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$HF_BIN" buckets sync "$OUT_DIR" "$OUT_B"
if [ "$FAILS" -eq 0 ]; then
  echo "OK" > "$WORK_ROOT/campaign.done"
else
  echo "PARTIAL_FAIL_$FAILS" > "$WORK_ROOT/campaign.done"
fi
echo "[cluster-a] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
