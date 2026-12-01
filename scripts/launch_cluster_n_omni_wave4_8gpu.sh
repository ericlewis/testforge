#!/usr/bin/env bash
# Cluster N (8x RTX 5090) Turnkey Launcher:
#   - GPUs 0-3: 4-way Warm-Start Two-Phase Stage-3 box_lora on real_box_grounding_v1 (>=0.60+ mIoU target)
#   - GPUs 4-7: 4-way Wave 4 Vision InfoNCE on real_vision_vqa_ocr_v1 + Wave 2/3 + OOD/Demo evals
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/dev/shm/cluster_n_omniv4_8gpu}"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/base_v114" "$DATA_DIR/omni_v21" \
         "$DATA_DIR/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave3" \
         "$DATA_DIR/real_box_grounding_v1" "$DATA_DIR/real_vision_vqa_ocr_v1" \
         "$DATA_DIR/eval_harness/multi_image_box_sealed_v1" \
         "$DATA_DIR/warm_start/w35_w25" "$DATA_DIR/warm_start/w35_box" \
         "$OUT_DIR"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

export PYTHONUNBUFFERED=1
# Preserve HF auth BEFORE overriding HF_HOME to /tmp/hf_cache (#995 catch)
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.cache/huggingface/token ]; then
  HF_TOKEN="$(tr -d '[:space:]' < /root/.cache/huggingface/token)"
  export HF_TOKEN
fi
export HF_HOME="/tmp/hf_cache"
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

PY_BIN="${PY_BIN:-/venv/main/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
HF_BIN="${HF_BIN:-/venv/main/bin/hf}"
REPO_DIR="${REPO_DIR:-/workspace/testforge}"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR/scripts:$REPO_DIR"

echo "[cluster-n] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="${HF_BUCKET_URI:-hf://buckets/ericlewis/tern-decisions-master-v20-bucket}"
echo "[cluster-n] Stage 0: Syncing models, Wave 2/3 + real_box_grounding_v1 + real_vision_vqa_ocr_v1 + sealed box + warm-starts..."
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave2"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave3" "$DATA_DIR/omniv3_vision_wave3"
"$HF_BIN" buckets sync "$B/data_packs/real_box_grounding_v1" "$DATA_DIR/real_box_grounding_v1"
"$HF_BIN" buckets sync "$B/data_packs/real_vision_vqa_ocr_v1" "$DATA_DIR/real_vision_vqa_ocr_v1"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
"$HF_BIN" buckets sync "$B/research/omni_v3_wave35_8gpu_campaign/w35_lora64_t64_i2000_s1400_nce40" "$DATA_DIR/warm_start/w35_w25"
"$HF_BIN" buckets sync "$B/research/omni_v3_wave35_8gpu_campaign/w35_lora64_t80_i2000_s1400_nce35_stage3_box_lora" "$DATA_DIR/warm_start/w35_box"
ln -sfn "$DATA_DIR" /root/bucket

echo "[cluster-n] Fail-Closed Eval Firewall Gate (Wave 2/3 + real_box_grounding_v1 + real_vision_vqa_ocr_v1)..."
"$PY_BIN" - \
  "$DATA_DIR/omniv3_vision_wave2/eval_firewall_receipt.json" \
  "$DATA_DIR/omniv3_vision_wave3/eval_firewall_receipt.json" \
  "$DATA_DIR/real_box_grounding_v1/eval_firewall_receipt.json" \
  "$DATA_DIR/real_vision_vqa_ocr_v1/eval_firewall_receipt.json" <<'PY'
import json, sys
from pathlib import Path

for p_str in sys.argv[1:]:
    p = Path(p_str)
    assert p.is_file(), f"Missing eval firewall receipt: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("verdict") == "GO", f"Firewall verdict != GO in {p}: {d.get('verdict')}"
    assert int(d.get("total_violations", 1)) == 0, f"Non-zero firewall violations in {p}: {d.get('total_violations')}"
    assert int(d.get("firewall_text_hash_count", 0)) > 0, f"Empty firewall_text_hash_count in {p}"
print("[cluster-n] Eval firewall gate PASSED (0 violations across all 4 packs).")
PY

STAGE3_BOX="$REPO_DIR/scripts/train_omni_v3_stage3_box.py"
TRAINER_W4="$REPO_DIR/scripts/train_omni_v3_wave25_infonce.py"
BOX_MAN="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
WARM_W25_CKPT="$DATA_DIR/warm_start/w35_w25/omni_v3_trainable.safetensors"
WARM_BOX_HEAD="$DATA_DIR/warm_start/w35_box/box_head.safetensors"
WARM_BOX_LORA="$DATA_DIR/warm_start/w35_box/box_lora.safetensors"
VISION_PACKS="$DATA_DIR/real_vision_vqa_ocr_v1,$DATA_DIR/omniv3_vision_wave2,$DATA_DIR/omniv3_vision_wave3"
CACHE_PT="$WORK_ROOT/infonce_cache_w4_48k.pt"

EXTRA_BOX_ARGS=()
if "$PY_BIN" "$STAGE3_BOX" --help 2>/dev/null | grep -q -- "--real-box-dir"; then
  EXTRA_BOX_ARGS+=(--real-box-dir "$DATA_DIR/real_box_grounding_v1")
elif "$PY_BIN" "$STAGE3_BOX" --help 2>/dev/null | grep -q -- "--box-pack-dir"; then
  EXTRA_BOX_ARGS+=(--box-pack-dir "$DATA_DIR/real_box_grounding_v1")
fi

EXTRA_INIT_BOX_LORA_ARGS=()
if [ -f "$WARM_BOX_LORA" ]; then
  EXTRA_INIT_BOX_LORA_ARGS+=(--init-box-lora "$WARM_BOX_LORA")
fi

EXTRA_W4_INIT_ARGS=()
if [ -f "$WARM_W25_CKPT" ]; then
  EXTRA_W4_INIT_ARGS+=(--init-omni-v3-ckpt "$WARM_W25_CKPT")
fi

if [ ! -f "$CACHE_PT" ]; then
  echo "[cluster-n] Stage 0.25: Precomputing 48k hi256 InfoNCE cache on GPU 4..."
  CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER_W4" \
    --precompute-cache-only --local-dir "$DATA_DIR" \
    --vision-pack-dir "$VISION_PACKS" \
    --out-dir "$OUT_DIR" --infonce-cache "$CACHE_PT" \
    --infonce-cache-max 48000 --max-per-bucket 50000 --infonce-max-patches 400
fi

echo "[cluster-n] Stage 1: Launching GPUs 0-3 (Warm-Start Stage-3 box_lora) + GPUs 4-7 (Wave 4 Vision InfoNCE)..."
PIDS=()

# --- GPUs 0-3: 4-way Warm-Start Two-Phase Stage-3 box_lora (0.0/0.0 drift) ---
# GPU 0: lr_box_lora=3e-5, phase1=300, steps=1400, absent_conf_weight=3.2
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$STAGE3_BOX" \
  --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
  --w25-ckpt "$WARM_W25_CKPT" --sealed-box-manifest "$BOX_MAN" \
  --out-dir "$OUT_DIR/cn_box_warm_lr3e5" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --box-lora-rank 28 --box-lora-alpha 28 \
  --no-reinit-box-head --init-box-head "$WARM_BOX_HEAD" "${EXTRA_INIT_BOX_LORA_ARGS[@]}" \
  --phase1-head-steps 300 --steps 1400 --lr-box-head 5e-4 --lr-box-lora 3e-5 \
  --absent-conf-weight 3.2 --max-absent-fp-gate 0.10 --seed 20261300 \
  "${EXTRA_BOX_ARGS[@]}" \
  > "$OUT_DIR/cn_box_warm_lr3e5.log" 2>&1 &
PIDS+=($!)

# GPU 1: lr_box_lora=5e-5, phase1=300, steps=1600, absent_conf_weight=3.2
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$STAGE3_BOX" \
  --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
  --w25-ckpt "$WARM_W25_CKPT" --sealed-box-manifest "$BOX_MAN" \
  --out-dir "$OUT_DIR/cn_box_warm_lr5e5" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --box-lora-rank 28 --box-lora-alpha 28 \
  --no-reinit-box-head --init-box-head "$WARM_BOX_HEAD" "${EXTRA_INIT_BOX_LORA_ARGS[@]}" \
  --phase1-head-steps 300 --steps 1600 --lr-box-head 5e-4 --lr-box-lora 5e-5 \
  --absent-conf-weight 3.2 --max-absent-fp-gate 0.10 --seed 20261301 \
  "${EXTRA_BOX_ARGS[@]}" \
  > "$OUT_DIR/cn_box_warm_lr5e5.log" 2>&1 &
PIDS+=($!)

# GPU 2: lr_box_lora=8e-5, phase1=400, steps=1600, absent_conf_weight=3.2
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$STAGE3_BOX" \
  --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
  --w25-ckpt "$WARM_W25_CKPT" --sealed-box-manifest "$BOX_MAN" \
  --out-dir "$OUT_DIR/cn_box_warm_lr8e5" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --box-lora-rank 28 --box-lora-alpha 28 \
  --no-reinit-box-head --init-box-head "$WARM_BOX_HEAD" "${EXTRA_INIT_BOX_LORA_ARGS[@]}" \
  --phase1-head-steps 400 --steps 1600 --lr-box-head 6e-4 --lr-box-lora 8e-5 \
  --absent-conf-weight 3.2 --max-absent-fp-gate 0.10 --seed 20261302 \
  "${EXTRA_BOX_ARGS[@]}" \
  > "$OUT_DIR/cn_box_warm_lr8e5.log" 2>&1 &
PIDS+=($!)

# GPU 3: lr_box_lora=5e-5, phase1=200, steps=1800, absent_conf_weight=3.2 (head-only light + longer P2)
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$STAGE3_BOX" \
  --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
  --w25-ckpt "$WARM_W25_CKPT" --sealed-box-manifest "$BOX_MAN" \
  --out-dir "$OUT_DIR/cn_box_warm_lr5e5_s1800" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --box-lora-rank 28 --box-lora-alpha 28 \
  --no-reinit-box-head --init-box-head "$WARM_BOX_HEAD" "${EXTRA_INIT_BOX_LORA_ARGS[@]}" \
  --phase1-head-steps 200 --steps 1800 --lr-box-head 4e-4 --lr-box-lora 5e-5 \
  --absent-conf-weight 3.2 --max-absent-fp-gate 0.10 --seed 20261303 \
  "${EXTRA_BOX_ARGS[@]}" \
  > "$OUT_DIR/cn_box_warm_lr5e5_s1800.log" 2>&1 &
PIDS+=($!)

# --- GPUs 4-7: 4-way Wave 4 Vision InfoNCE on real_vision_vqa_ocr_v1 + Wave 2/3 ---
# GPU 4: def_tok=64, w_nce=0.35, max_scale=0.085, s=1400
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER_W4" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/cn_w4_t64_nce35_s1400" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  "${EXTRA_W4_INIT_ARGS[@]}" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 1600 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.35 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261304 > "$OUT_DIR/cn_w4_t64_nce35_s1400.log" 2>&1 &
PIDS+=($!)

# GPU 5: def_tok=64, w_nce=0.40, max_scale=0.085, s=1400
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$TRAINER_W4" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/cn_w4_t64_nce40_s1400" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  "${EXTRA_W4_INIT_ARGS[@]}" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261305 > "$OUT_DIR/cn_w4_t64_nce40_s1400.log" 2>&1 &
PIDS+=($!)

# GPU 6: def_tok=80, w_nce=0.35, max_scale=0.085, s=1400
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$TRAINER_W4" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/cn_w4_t80_nce35_s1400" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  "${EXTRA_W4_INIT_ARGS[@]}" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 80 --highres-image-tokens 256 \
  --stage05-steps 1600 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.35 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261306 > "$OUT_DIR/cn_w4_t80_nce35_s1400.log" 2>&1 &
PIDS+=($!)

# GPU 7: def_tok=80, w_nce=0.40, max_scale=0.085, s=1400
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$TRAINER_W4" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/cn_w4_t80_nce40_s1400" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  "${EXTRA_W4_INIT_ARGS[@]}" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 80 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261307 > "$OUT_DIR/cn_w4_t80_nce40_s1400.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[cluster-n] WARNING: GPU $idx exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done
echo "[cluster-n] Stage 1 finished (fails=$FAILS). Launching parallel OOD & Demo evals on GPUs 4-7..."

W4_ARMS=(
  cn_w4_t64_nce35_s1400
  cn_w4_t64_nce40_s1400
  cn_w4_t80_nce35_s1400
  cn_w4_t80_nce40_s1400
)
EPIDS=()
for idx in "${!W4_ARMS[@]}"; do
  gpu=$((idx + 4))
  arm="${W4_ARMS[$idx]}"
  adir="$OUT_DIR/$arm"
  (
    if [ -f "$adir/omni_v3_trainable.safetensors" ]; then
      CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$REPO_DIR/src/testforge/eval/vision_ood_gate.py" \
        --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
        --model "$adir" \
        --out "$adir/vision_ood_gate.json" --markdown-out "$adir/vision_ood_gate.md" \
        > "$adir/vision_ood_gate.log" 2>&1 || true
      CUDA_VISIBLE_DEVICES="$gpu" "$PY_BIN" "$REPO_DIR/scripts/eval_omni_realworld_demo.py" \
        --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
        --candidate "$adir" \
        --out "$adir/realworld_demo_card.json" --markdown-out "$adir/realworld_demo_card.md" \
        > "$adir/realworld_demo_card.log" 2>&1 || true
    fi
  ) &
  EPIDS+=($!)
done
for pid in "${EPIDS[@]}"; do wait "$pid" || true; done

echo "[cluster-n] Stage 3: Generating Cluster N summary & syncing to HF Bucket..."
"$PY_BIN" - "$OUT_DIR" <<'PY' > "$OUT_DIR/cluster_n_summary.json"
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
box_runs = {}
for p in sorted(out.glob("cn_box_*/omni_v3_stage3_box_report.json")):
    box_runs[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
w4_runs = {}
for p in sorted(out.glob("cn_w4_*/vision_ood_gate.json")):
    demo_p = p.parent / "realworld_demo_card.json"
    w4_runs[p.parent.name] = {
        "vision_ood_gate": json.loads(p.read_text(encoding="utf-8")),
        "realworld_demo_card": json.loads(demo_p.read_text(encoding="utf-8")) if demo_p.is_file() else None,
    }
print(json.dumps({"box_runs": box_runs, "w4_runs": w4_runs}, indent=2))
PY

"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/cluster_n_omniv4_8gpu_campaign" \
  --exclude "shards/*" --exclude "*/shards/*"
echo "OK" > "$WORK_ROOT/campaign.done"
echo "[cluster-n] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
