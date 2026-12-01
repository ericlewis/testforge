#!/usr/bin/env bash
# Wave 3.5 Herb-Omni v3 Production-GO 8-GPU Campaign (#876 / #877 / #880)
# Fixes all 3 Wave 3 causal OOD findings:
#   1. Stronger Stage-2 InfoNCE anchor (w_nce=0.35-0.45) to prevent Stage-2 retrieval decay
#   2. Visual-token norm control (--default-image-tokens 64-96 + --vision-proj-max-scale 0.080-0.090)
#   3. Anti-blank-prior Stage-2 step cap (1200-1600 steps) + #868 real_acc - blank_acc selector
#   4. Stage-3 decoupled two-phase SpatialBoxHeadV3 warmup -> low-LR box_lora (5e-5)
set -euo pipefail

WORK_ROOT="/dev/shm/omniv3_wave35_8gpu"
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

echo "[wave35-8gpu] Waiting for pip bootstrap (if still running)..."
for _i in $(seq 1 90); do
  [ -f /tmp/pip_onstart.done ] && break
  sleep 2
done

B="hf://buckets/ericlewis/tern-decisions-master-v20-bucket"
echo "[wave35-8gpu] Stage 0: Syncing v1.1.4 + omni_v21 + Wave 2 + Wave 3 packs + sealed box into /dev/shm..."
"$HF_BIN" buckets sync "$B/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged" "$DATA_DIR/base_v114"
"$HF_BIN" buckets sync "$B/r3_omni_archive_20261130/stage_omni_v21_bf16" "$DATA_DIR/omni_v21"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave2" "$DATA_DIR/omniv3_vision_wave2"
"$HF_BIN" buckets sync "$B/data_packs/omniv3_vision_wave3" "$DATA_DIR/omniv3_vision_wave3"
"$HF_BIN" buckets sync "$B/eval_harness/multi_image_box_sealed_v1" "$DATA_DIR/eval_harness/multi_image_box_sealed_v1"
ln -sfn "$DATA_DIR" /root/bucket

echo "[wave35-8gpu] Fail-Closed Eval Firewall Gate (Wave 2 + Wave 3)..."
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
print("[wave35-8gpu] Eval firewall gate PASSED (0 violations across Wave 2 + Wave 3).")
PY

TRAINER="$REPO_DIR/scripts/train_omni_v3_wave25_infonce.py"
STAGE3_BOX="$REPO_DIR/scripts/train_omni_v3_stage3_box.py"
BOX_MAN="$DATA_DIR/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
CACHE_PT="$WORK_ROOT/infonce_cache_w35_48k.pt"
VISION_PACKS="$DATA_DIR/omniv3_vision_wave2,$DATA_DIR/omniv3_vision_wave3"

if [ ! -f "$CACHE_PT" ]; then
  echo "[wave35-8gpu] Stage 0.25: Precomputing 48k hi256 InfoNCE cache on GPU 0..."
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
    --precompute-cache-only --local-dir "$DATA_DIR" \
    --vision-pack-dir "$VISION_PACKS" \
    --out-dir "$OUT_DIR" --infonce-cache "$CACHE_PT" \
    --infonce-cache-max 48000 --max-per-bucket 50000 --infonce-max-patches 400
fi

echo "[wave35-8gpu] Stage 1: Launching 8 Parallel Wave 3.5 Arms (norm-controlled, w_nce=0.35-0.45, anti-blank-prior)..."
PIDS=()

# GPU 0: Wave 2.5 anchor on Wave 2+3 (def_tok=64, i=1400, s2=1400, w_nce=0.35, max_scale=0.085)
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t64_i1400_s1400_nce35" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 1400 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.35 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261230 > "$OUT_DIR/w35_lora64_t64_i1400_s1400_nce35.log" 2>&1 &
PIDS+=($!)

# GPU 1: def_tok=64, i=2000, s2=1400, w_nce=0.40, max_scale=0.085
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t64_i2000_s1400_nce40" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261231 > "$OUT_DIR/w35_lora64_t64_i2000_s1400_nce40.log" 2>&1 &
PIDS+=($!)

# GPU 2: def_tok=64, i=2400, s2=1400, w_nce=0.45, max_scale=0.085
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t64_i2400_s1400_nce45" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 2400 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.45 \
  --vision-proj-max-scale 0.085 --noul-boost 1.35 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261232 > "$OUT_DIR/w35_lora64_t64_i2400_s1400_nce45.log" 2>&1 &
PIDS+=($!)

# GPU 3: def_tok=80, i=2000, s2=1400, w_nce=0.35, max_scale=0.085
CUDA_VISIBLE_DEVICES=3 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t80_i2000_s1400_nce35" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 80 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.35 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261233 > "$OUT_DIR/w35_lora64_t80_i2000_s1400_nce35.log" 2>&1 &
PIDS+=($!)

# GPU 4: def_tok=96, i=2000, s2=1400, w_nce=0.40, tighter max_scale=0.080
CUDA_VISIBLE_DEVICES=4 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t96_i2000_s1400_nce40" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 96 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 3e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.080 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261234 > "$OUT_DIR/w35_lora64_t96_i2000_s1400_nce40.log" 2>&1 &
PIDS+=($!)

# GPU 5: Shorter Stage-2 anti-blank-prior (s2=1200) + stronger text_kl=0.50
CUDA_VISIBLE_DEVICES=5 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t64_i1600_s1200_kl50" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 1600 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1200 --stage2-lr 2.5e-5 --text-decision-kl-weight 0.50 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.085 --noul-boost 1.35 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261235 > "$OUT_DIR/w35_lora64_t64_i1600_s1200_kl50.log" 2>&1 &
PIDS+=($!)

# GPU 6: Higher-capacity LoRA r=96, def_tok=64, i=2000, s2=1400, w_nce=0.40
CUDA_VISIBLE_DEVICES=6 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora96_t64_i2000_s1400_nce40" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 96 --lora-alpha 96 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 2000 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1400 --stage2-lr 2.5e-5 --text-decision-kl-weight 0.40 --infonce-stage2-weight 0.40 \
  --vision-proj-max-scale 0.085 --noul-boost 1.3 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261236 > "$OUT_DIR/w35_lora96_t64_i2000_s1400_nce40.log" 2>&1 &
PIDS+=($!)

# GPU 7: i=2400, s2=1600, w_nce=0.45, max_scale=0.090
CUDA_VISIBLE_DEVICES=7 "$PY_BIN" "$TRAINER" \
  --arm gated_lora --local-dir "$DATA_DIR" --vision-pack-dir "$VISION_PACKS" \
  --out-dir "$OUT_DIR/w35_lora64_t64_i2400_s1600_nce45" --infonce-cache "$CACHE_PT" --sealed-box-manifest "$BOX_MAN" \
  --lora-rank 64 --lora-alpha 64 --default-image-tokens 64 --highres-image-tokens 256 \
  --stage05-steps 2400 --stage05-proj-lr 5e-4 --stage05-lora-lr 1.5e-4 \
  --stage2-steps 1600 --stage2-lr 2.5e-5 --text-decision-kl-weight 0.35 --infonce-stage2-weight 0.45 \
  --vision-proj-max-scale 0.090 --noul-boost 1.35 --box-weight 0.0 --max-per-bucket 50000 \
  --seed 20261237 > "$OUT_DIR/w35_lora64_t64_i2400_s1600_nce45.log" 2>&1 &
PIDS+=($!)

FAILS=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "[wave35-8gpu] WARNING: GPU $idx exited non-zero!"
    FAILS=$((FAILS + 1))
  fi
done
echo "[wave35-8gpu] Stage 1+2 finished (fails=$FAILS). Launching parallel 8-GPU OOD & Demo evals..."

EPIDS=()
ARMS=(
  w35_lora64_t64_i1400_s1400_nce35
  w35_lora64_t64_i2000_s1400_nce40
  w35_lora64_t64_i2400_s1400_nce45
  w35_lora64_t80_i2000_s1400_nce35
  w35_lora64_t96_i2000_s1400_nce40
  w35_lora64_t64_i1600_s1200_kl50
  w35_lora96_t64_i2000_s1400_nce40
  w35_lora64_t64_i2400_s1600_nce45
)
for i in "${!ARMS[@]}"; do
  arm="${ARMS[$i]}"
  adir="$OUT_DIR/$arm"
  (
    if [ -f "$adir/omni_v3_trainable.safetensors" ]; then
      CUDA_VISIBLE_DEVICES="$i" "$PY_BIN" "$REPO_DIR/src/testforge/eval/vision_ood_gate.py" \
        --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
        --trainable-ckpt "$adir/omni_v3_trainable.safetensors" \
        --out "$adir/vision_ood_gate.json" --markdown-out "$adir/vision_ood_gate.md" \
        > "$adir/vision_ood_gate.log" 2>&1 || true
      CUDA_VISIBLE_DEVICES="$i" "$PY_BIN" "$REPO_DIR/scripts/eval_omni_realworld_demo.py" \
        --base-v114 "$DATA_DIR/base_v114" --omni-v21 "$DATA_DIR/omni_v21" \
        --trainable-ckpt "$adir/omni_v3_trainable.safetensors" \
        --out "$adir/realworld_demo_card.json" --markdown-out "$adir/realworld_demo_card.md" \
        > "$adir/realworld_demo_card.log" 2>&1 || true
    fi
  ) &
  EPIDS+=($!)
done
for pid in "${EPIDS[@]}"; do wait "$pid" || true; done

echo "[wave35-8gpu] Stage 3: Selecting Best Wave 3.5 Arm via real_acc - blank_acc (#868) & launching Two-Phase Stage-3 box_lora..."
if [ -f "$STAGE3_BOX" ]; then
  read -r BEST_ARM BEST_LORA_R BEST_DEF_TOK < <("$PY_BIN" - "$OUT_DIR" <<'PY'
import json, re, sys
from pathlib import Path
root = Path(sys.argv[1])
cands = []
for p in sorted(root.glob("w35_*/vision_ood_gate.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    bms = d.get("benchmarks") or {}
    lifts = []
    chartqa_ok = True
    for bname, b in bms.items():
        if not isinstance(b, dict):
            continue
        if "real_acc" in b and "blank_acc" in b:
            diff = float(b["real_acc"]) - float(b["blank_acc"])
            lifts.append(diff)
            if "chartqa" in bname.lower() and diff <= 0.0:
                chartqa_ok = False
        elif "real_vs_blank_lift" in b:
            diff = float(b["real_vs_blank_lift"])
            lifts.append(diff)
            if "chartqa" in bname.lower() and diff <= 0.0:
                chartqa_ok = False
    mean_lift = (sum(lifts) / len(lifts)) if lifts else float((d.get("summary") or {}).get("mean_real_vs_blank_lift", -1e9))
    cands.append((1 if chartqa_ok else 0, mean_lift, p.parent.name))
if not cands:
    print("NONE 64 64")
    raise SystemExit(0)
cands.sort(reverse=True)
best = cands[0][2]
lora_r = 96 if "lora96" in best else 64
m_tok = re.search(r"_t(\d+)_", best)
def_tok = int(m_tok.group(1)) if m_tok else 64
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
    echo "[wave35-8gpu] Best Stage-2 Winner: $BEST_ARM (lora_r=$BEST_LORA_R, def_tok=$BEST_DEF_TOK) -> Two-Phase Stage-3 box_lora (head warmup + 5e-5 box_lora)..."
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
      --steps 1600 --lr-box-lora 5e-5 --lr-box-head 1.5e-3 \
      > "$OUT_DIR/${BEST_ARM}_stage3_box_lora.log" 2>&1
  fi
fi

echo "[wave35-8gpu] Stage 4: Syncing Wave 3.5 results directly to HF Bucket..."
"$HF_BIN" buckets sync "$OUT_DIR" "$B/research/omni_v3_wave35_8gpu_campaign" \
  --exclude "shards/*" --exclude "*/shards/*"
echo "OK" > "$WORK_ROOT/campaign.done"
echo "[wave35-8gpu] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
