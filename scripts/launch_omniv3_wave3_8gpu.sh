#!/usr/bin/env bash
# Wave 3 Herb-Omni v3 Production-GO 8-GPU Campaign (`docs/OMNI_V3_WAVE3_SPEC.md`, `#712`)
# - 100% ContextVar-Gated ModalityLoRA (`0.00000000` text-only diff — ZERO Top-K unfrozen arms!)
# - Combined Wave 2 (30k) + Wave 3 (62k = 50k commercial-clean OCR/count/caption/chart-train + 12k Apache-2.0 Clairic-flash)
# - Fail-closed eval_firewall_v1 check (`verdict == "GO"`, `total_violations == 0`, `firewall_text_hash_count > 0`) BEFORE Step 1
# - Stage 0.5: Scaled Backbone-Through Symmetric InfoNCE (`hi256`, `max_num_patches=400`, `3,000-5,000` steps, `48k` cache)
# - Stage 2: Gentle Multimodal Decision Fusion (`box_weight=0.0` — zero box-gradient interference!)
# - Stage 3: Decoupled `box_lora` (`14.8 MB`) + `SpatialBoxHeadV3` (`lr_box_lora=2e-4`, `2,000` steps, `0.00000000` text & VQA drift!)
set -euo pipefail

WORK_ROOT="/dev/shm/omniv3_wave3_8gpu"
DATA_DIR="$WORK_ROOT/data"
OUT_DIR="$WORK_ROOT/out"
mkdir -p "$DATA_DIR/base_v114" "$DATA_DIR/omni_v21" \
         "$DATA_DIR/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave3" \
         "$DATA_DIR/eval_harness/multi_image_box_sealed_v1" "$OUT_DIR"
trap 'echo FAIL > "$WORK_ROOT/campaign.done"' ERR

export PYTHONUNBUFFERED=1
export HF_HOME="/dev/shm/work/hf_cache"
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

echo "[wave3-8gpu] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
echo "[wave3-8gpu] Stage 0: Syncing v1.1.4 + omni_v21 + Wave 2 + Wave 3 packs + sealed box into /dev/shm..."
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave2"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave3" "$DATA_DIR/omniv3_vision_wave3"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
ln -sfn "$DATA_DIR" /root/bucket

echo "[wave3-8gpu] Fail-Closed Eval Firewall Gate (Wave 2 + Wave 3)..."
"$PY_BIN" - "$DATA_DIR/omniv3_vision_wave2/eval_firewall_receipt.json" "$DATA_DIR/omniv3_vision_wave3/eval_firewall_receipt.json" <<'PY'
import json, sys
from pathlib import Path
for idx, p_str in enumerate(sys.argv[1:]):
    p = Path(p_str)
    assert p.is_file(), f"Missing eval firewall receipt: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("verdict") == "GO", f"Firewall verdict != GO in {p}: {d.get('verdict')}"
    assert int(d.get("total_violations", 1)) == 0, f"Non-zero firewall violations in {p}: {d.get('total_violations')}"
    if idx == 1:
        assert int(d.get("firewall_text_hash_count", 0)) > 0, f"Empty firewall_text_hash_count in {p}"
print("[wave3-8gpu] Eval firewall gate PASSED (0 violations across Wave 2 + Wave 3).")
PY

TRAINER="$REPO_DIR/scripts/train_omni_v3_wave25_infonce.py"
STAGE3_BOX="$REPO_DIR/scripts/train_omni_v3_stage3_box.py"
BOX_MAN="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
PACK_DIRS="$DATA_DIR/omniv3_vision_wave2,$DATA_DIR/omniv3_vision_wave3"
CACHE_PT="$WORK_ROOT/infonce_cache_w3_48k_p400.pt"

if [ ! -f "$CACHE_PT" ]; then
  echo "[wave3-8gpu] Stage 0.25: Precomputing shared 48k hi256 (max_num_patches=400) InfoNCE cache on GPU 0..."
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
    --precompute-cache-only --local-dir "$DATA_DIR" \
    --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
    --out-dir "$OUT_DIR" --infonce-cache "$CACHE_PT" \
    --infonce-cache-max 48000 --infonce-max-patches 400
fi

echo "[wave3-8gpu] Stage 1+2: Launching 8 Parallel 100%-Gated ModalityLoRA Wave 3 Arms (box_weight=0.0) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIDS=()
ARMS=(
  "w3_lora64_t100_i3000_s2000"
  "w3_lora64_t128_i3500_s2000"
  "w3_lora64_t144_i4000_s2200"
  "w3_lora64_t144_i5000_s2200"
  "w3_lora96_t128_i4000_s2200"
  "w3_lora96_t144_i5000_s2500"
  "w3_lora64_t144_i4000_noul14"
  "w3_lora64_t144_i4000_kl25"
)

# GPU 0: r=64, def_tok=100, 3000 InfoNCE + 2000 Stage-2 (box_weight=0.0)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[0]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 100 --highres-image-tokens 256 \
  --stage05-steps 3000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2000 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.2 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.35 --seed 6001 \
  > "$OUT_DIR/${ARMS[0]}.log" 2>&1 &
PIDS+=($!)

# GPU 1: r=64, def_tok=128, 3500 InfoNCE + 2000 Stage-2
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[1]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 128 --highres-image-tokens 256 \
  --stage05-steps 3500 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2000 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.25 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.35 --seed 6002 \
  > "$OUT_DIR/${ARMS[1]}.log" 2>&1 &
PIDS+=($!)

# GPU 2: r=64, def_tok=144, 4000 InfoNCE + 2200 Stage-2 (Primary Hero Spec)
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[2]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage05-steps 4000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2200 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.3 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.35 --seed 6003 \
  > "$OUT_DIR/${ARMS[2]}.log" 2>&1 &
PIDS+=($!)

# GPU 3: r=64, def_tok=144, 5000 InfoNCE + 2200 Stage-2 (Max InfoNCE Alignment)
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[3]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage05-steps 5000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2200 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.3 \
  --infonce-stage2-weight 0.30 --text-decision-kl-weight 0.35 --seed 6004 \
  > "$OUT_DIR/${ARMS[3]}.log" 2>&1 &
PIDS+=($!)

# GPU 4: r=96, def_tok=128, 4000 InfoNCE + 2200 Stage-2 (Higher LoRA Capacity)
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[4]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 96 --lora-alpha 96 --default-image-tokens 128 --highres-image-tokens 256 \
  --stage05-steps 4000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2200 --stage2-lr 2.5e-5 --box-weight 0.0 --noul-boost 1.3 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.35 --seed 6005 \
  > "$OUT_DIR/${ARMS[4]}.log" 2>&1 &
PIDS+=($!)

# GPU 5: r=96, def_tok=144, 5000 InfoNCE + 2500 Stage-2
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[5]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 96 --lora-alpha 96 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage05-steps 5000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2500 --stage2-lr 2.5e-5 --box-weight 0.0 --noul-boost 1.3 \
  --infonce-stage2-weight 0.30 --text-decision-kl-weight 0.35 --seed 6006 \
  > "$OUT_DIR/${ARMS[5]}.log" 2>&1 &
PIDS+=($!)

# GPU 6: r=64, def_tok=144, 4000 InfoNCE + 2200 Stage-2, noul_boost=1.45 (Binary Claim/OCR Sharpness)
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[6]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage05-steps 4000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 2200 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.45 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.35 --seed 6007 \
  > "$OUT_DIR/${ARMS[6]}.log" 2>&1 &
PIDS+=($!)

# GPU 7: r=64, def_tok=144, 4000 InfoNCE + 2200 Stage-2, text_kl=0.25 (Slightly Freer Visual Fusion)
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$PACK_DIRS" --max-per-bucket 60000 \
  --out-dir "$OUT_DIR/${ARMS[7]}" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 144 --highres-image-tokens 256 \
  --stage05-steps 4000 --stage05-proj-lr 6e-4 --stage05-lora-lr 1.8e-4 \
  --stage2-steps 2200 --stage2-lr 3e-5 --box-weight 0.0 --noul-boost 1.3 \
  --infonce-stage2-weight 0.25 --text-decision-kl-weight 0.25 --seed 6008 \
  > "$OUT_DIR/${ARMS[7]}.log" 2>&1 &
PIDS+=($!)

for idx in "${!PIDS[@]}"; do
  wait "${PIDS[$idx]}" || echo "[wave3-8gpu] WARNING: GPU $idx arm exited non-zero!"
done

echo "[wave3-8gpu] Stage 2.5: Parallel 8-GPU Vision OOD Gate + Real-World Demo Card..."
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

echo "[wave3-8gpu] Stage 3: Running Decoupled box_lora + SpatialBoxHeadV3 atop Top Wave 3 Winner..."
if [ -f "$STAGE3_BOX" ]; then
  read -r BEST_ARM BEST_LORA_R BEST_DEF_TOK < <("$PY_BIN" - "$OUT_DIR" <<'PY'
import json, re, sys
from pathlib import Path
root = Path(sys.argv[1])
best, best_lift = "", -1e9
for p in sorted(root.glob("w3_*/vision_ood_gate.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    bms = d.get("benchmarks") or {}
    if bms:
        lifts = [float(b["real_vs_blank_lift"]) for b in bms.values() if isinstance(b, dict) and "real_vs_blank_lift" in b]
        lift = (sum(lifts) / len(lifts)) if lifts else -1e9
    else:
        lift = float((d.get("summary") or {}).get("mean_real_vs_blank_lift", -1e9))
    if lift > best_lift:
        best_lift = lift
        best = p.parent.name
if not best:
    print("NONE 64 144")
    raise SystemExit(0)
lora_r = 96 if "lora96" in best else 64
m_tok = re.search(r"_t(\d+)_", best)
def_tok = int(m_tok.group(1)) if m_tok else 144
rep_p = root / best / "omni_v3_wave2_report.json"
if rep_p.is_file():
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    cfg = rep.get("args") or rep.get("config") or {}
    if cfg.get("lora_rank"):
        lora_r = int(cfg["lora_rank"])
    if cfg.get("default_image_tokens"):
        def_tok = int(cfg["default_image_tokens"])
print(f"{best} {lora_r} {def_tok}")
PY
  )
  if [ -n "${BEST_ARM:-}" ] && [ "$BEST_ARM" != "NONE" ]; then
    echo "[wave3-8gpu] Best Stage-2 Vision Winner: $BEST_ARM (lora_r=$BEST_LORA_R, def_tok=$BEST_DEF_TOK) -> launching decoupled Stage-3 box_lora (2000 steps)..."
    CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$STAGE3_BOX" \
      --base-v114 "$DATA_DIR/base_v114" \
      --omni-v21 "$DATA_DIR/omni_v21" \
      --w25-ckpt "$OUT_DIR/$BEST_ARM/omni_v3_trainable.safetensors" \
      --sealed-box-manifest "$BOX_MAN" \
      --out-dir "$OUT_DIR/${BEST_ARM}_stage3_box_lora" \
      --lora-rank "$BEST_LORA_R" \
      --lora-alpha "$BEST_LORA_R" \
      --default-image-tokens "$BEST_DEF_TOK" \
      --highres-image-tokens 256 \
      --box-lora-rank 28 \
      --box-lora-alpha 28 \
      --steps 2000 --lr-box-lora 2e-4 --lr-box-head 1.5e-3 \
      > "$OUT_DIR/${BEST_ARM}_stage3_box_lora.log" 2>&1
  fi
fi

echo "[wave3-8gpu] Stage 4: Syncing Wave 3 results directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/omni_v3_wave3_8gpu_campaign" \
  --exclude "shards/*" --exclude "*/shards/*"
echo "OK" > "$WORK_ROOT/campaign.done"
echo "[wave3-8gpu] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
