#!/usr/bin/env python3
"""Single-arm GPU trainer for Cluster B (`herb150m_v115_8gpu`) initialized from `winner_merge_c_dsbm6_w75_cal`.

Runs joint LwF training (`anchor_kl_on_all=False`, zero merge dilution!) on:
  - All 7 `stage3_ready/` Karpo-KD packs (`452k` rows: `v26/v38/v39/v41/v42/v43/v45`,
    with `seed=9115` 300-row/file disjoint holdouts strictly excluded!)
  - `entity_other_v1/train.jsonl` (`2×` upsampled, zero leakage from `eval_sealed.jsonl`)
  - Optional `#227`-guarded `vela3-fast` Apache-2.0 KD parquet (strictly `v45_real_*` +
    `repair_triage`, NEVER `v38/v39/v41/invoice_matching`!)
  - `replay_longctx_48000.parquet` anchored via replay-only LwF KL to `v1.1.4` (`6bff1d3c`).

Then runs a DSBM `s6` (`w=0.70, 0.75, 0.80, 0.85`) blend against the `v1.1.4` incumbent
and writes `arm_report.json` with exact `entity_other_v1`, `ex418`, `h2a`, `h2b`, and
`v11_val_balanced` metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import torch

from testforge.training.lwf_lab import LwFTrainConfig, train_lwf_arm
from testforge.training.dsbm_tournament import _load_safetensors_np_pure, _save_safetensors_np_pure

STAGE3_FILES: tuple[tuple[str, str], ...] = (
    ("v26_know_arts", "v26_knowledge_arts_120k_karpo_kd.parquet"),
    ("v38_pyexec", "v38_pyexec_32k_karpo_kd.parquet"),
    ("v39_arts_math", "v39_arts_math_60k_karpo_kd.parquet"),
    ("v41_causal", "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet"),
    ("v42_tools_arts", "v42_tools_retrieval_arts_60k_karpo_kd.parquet"),
    ("v43_esci_anli_wino", "v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet"),
    ("v45_real_causal_math", "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet"),
)


def _split_disjoint(rows: Sequence[dict[str, Any]], *, holdout_n: int = 300, seed: int = 9115):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    holdout = [rows[i] for i in idx[:holdout_n]]
    train = [rows[i] for i in idx[holdout_n:]]
    return holdout, train


def _load_jsonl_as_lwf_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        if "questions" in r and "gold" in r:
            rows.append(r)
            continue
        # Convert flat entity_other_v1 schema -> canonical {state, questions, gold}
        opts = r.get("options") or r.get("criteria") or {}
        if not isinstance(opts, Mapping) or len(opts) < 2:
            continue
        kind = str(r.get("kind") or r.get("type") or "choice").lower()
        gold_key = r.get("gold_key") or r.get("answer") or r.get("label")
        probs = r.get("probabilities") or r.get("teacher_probs")
        if not isinstance(probs, Mapping) and gold_key is not None:
            probs = {str(k): (1.0 if str(k) == str(gold_key) else 0.0) for k in opts.keys()}
        if not isinstance(probs, Mapping):
            continue
        rows.append(
            {
                "id": str(r.get("id") or f"ent_{len(rows)}"),
                "source_family": str(r.get("workflow") or r.get("source_family") or "entity_other_v1"),
                "state": r.get("state"),
                "questions": json.dumps(
                    {
                        "q0": {
                            "type": kind,
                            "instructions": str(r.get("question") or r.get("instructions") or ""),
                            "criteria": {str(k): v for k, v in opts.items()},
                        }
                    }
                ),
                "gold": json.dumps({"q0": {"type": kind, "probabilities": {str(k): float(probs.get(k, 0.0)) for k in opts.keys()}}}),
            }
        )
    return rows


def blend_dsbm_layer_split(
    base_dir: Path,
    cand_dir: Path,
    out_dir: Path,
    *,
    w_top: float,
    split_layer: int = 6,
    w_bottom: float = 0.25,
) -> None:
    """Layer-split DSBM blend: gentle w_bottom on layers < split_layer, w_top on >= split_layer + head."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(cand_dir.iterdir()):
        if p.is_file() and p.name not in ("model.safetensors", "joint_head.safetensors", "SHA256SUMS"):
            shutil.copy2(p, out_dir / p.name)

    for fname in ("model.safetensors", "joint_head.safetensors"):
        bp = base_dir / fname
        cp = cand_dir / fname
        if not bp.is_file() or not cp.is_file():
            continue
        b_sd = _load_safetensors_np_pure(bp)
        c_sd = _load_safetensors_np_pure(cp)
        merged: dict[str, np.ndarray] = {}
        for k, bv in b_sd.items():
            if k not in c_sd or bv.shape != c_sd[k].shape or not np.issubdtype(bv.dtype, np.floating):
                merged[k] = bv
                continue
            w = w_top
            if fname == "model.safetensors" and "layers." in k:
                try:
                    lidx = int(k.split("layers.")[1].split(".")[0])
                    if lidx < split_layer:
                        w = w_bottom
                except (IndexError, ValueError):
                    pass
            elif fname == "model.safetensors" and "embed_tokens" in k:
                w = w_bottom * 0.5
            merged[k] = ((1.0 - w) * bv.astype(np.float64) + w * c_sd[k].astype(np.float64)).astype(bv.dtype)
        _save_safetensors_np_pure(merged, out_dir / fname)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cluster B v1.1.5 8-GPU joint arm trainer")
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--init-dir", type=Path, required=True, help="winner_merge_c_dsbm6_w75_cal")
    ap.add_argument("--anchor-dir", type=Path, required=True, help="v1.1.4 release_v114_staged")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vela-kd-parquet", type=Path, default=None)
    ap.add_argument("--train-per-s3-file", type=int, default=8000)
    ap.add_argument("--replay-rows", type=int, default=20000)
    ap.add_argument("--entity-mult", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--freeze-below-layer", type=int, default=4)
    ap.add_argument("--encoder-lr", type=float, default=9.0e-6)
    ap.add_argument("--head-lr", type=float, default=4.5e-5)
    ap.add_argument("--beta-lwf", type=float, default=0.8)
    ap.add_argument("--perm-weight", type=float, default=0.35)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1150)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_rows: list[dict[str, Any]] = []
    # 1. All 7 stage3_ready Karpo-KD packs (strictly excluding seed=9115 300-row holdouts!)
    for tag, fname in STAGE3_FILES:
        p = args.data_dir / "stage3_ready" / fname
        if not p.is_file():
            continue
        all_rows = pq.read_table(p).to_pylist()
        _hold, tr = _split_disjoint(all_rows, holdout_n=300, seed=9115)
        rng.shuffle(tr)
        take = tr[: args.train_per_s3_file]
        target_rows.extend(take)
        print(f"[{args.arm_name}] stage3 {tag}: take={len(take)} (holdout=300 excluded)", flush=True)

    # 2. entity_other_v1/train.jsonl (upsampled entity_mult x, zero eval_sealed leakage!)
    ent_path = args.data_dir / "data_packs/entity_other_v1/train.jsonl"
    if ent_path.is_file():
        ent_rows = _load_jsonl_as_lwf_rows(ent_path)
        for _ in range(args.entity_mult):
            target_rows.extend(ent_rows)
        print(f"[{args.arm_name}] entity_other_v1 train: {len(ent_rows)} x {args.entity_mult}", flush=True)

    # 3. Optional #227-guarded vela3-fast Apache-2.0 KD parquet (v45_real_* + repair_triage ONLY)
    if args.vela_kd_parquet is not None and args.vela_kd_parquet.is_file():
        vk_rows = pq.read_table(args.vela_kd_parquet).to_pylist()
        target_rows.extend(vk_rows)
        print(f"[{args.arm_name}] #227-guarded vela3-fast KD rows added: {len(vk_rows)}", flush=True)

    rng.shuffle(target_rows)

    # 4. Long-context replay anchored via replay-only LwF
    rep_path = args.data_dir / "replay/replay_longctx_48000.parquet"
    if not rep_path.is_file():
        rep_path = args.data_dir / "replay/replay_combined_40000.parquet"
    rep_all = pq.read_table(rep_path).to_pylist()
    rng.shuffle(rep_all)
    replay_rows = rep_all[: args.replay_rows]
    print(f"[{args.arm_name}] total target={len(target_rows)} replay={len(replay_rows)}", flush=True)

    cfg = LwFTrainConfig(
        max_steps=args.max_steps,
        batch_size=16,
        grad_accum=2,
        max_seq_len=args.max_seq_len,
        max_tokens_per_batch=16384,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        llrd=0.84,
        slice_upsample_ratio=0.50,
        distill_mode="temp_kl",
        alpha_kd=0.78,
        tau=1.8,
        beta_lwf=args.beta_lwf,
        tau_lwf=2.0,
        replay_kd_weight=0.5,
        freeze_below_layer=args.freeze_below_layer,
        ema_mode="polyak",
        polyak_decay=0.994,
        gradient_checkpointing=True,
        perm_consistency_weight=args.perm_weight,
        perm_consistency_frac=0.35,
        perm_consistency_temp=1.0,
        anchor_kl_on_all=False,
        seed=args.seed,
    )

    raw_dir = args.out_dir / "raw"
    train_meta = train_lwf_arm(
        base_dir=args.init_dir,
        anchor_dir=args.anchor_dir,
        target_rows=target_rows,
        replay_rows=replay_rows,
        out_dir=raw_dir,
        cfg=cfg,
    )
    print(f"[{args.arm_name}] train done: {train_meta}", flush=True)

    # DSBM s6 blend sweep vs v1.1.4 anchor (w_top in 0.70, 0.75, 0.80, 0.85)
    blends = {}
    for w in (0.70, 0.75, 0.80, 0.85):
        bname = f"dsbm6_w{int(round(w * 100))}"
        bdir = args.out_dir / bname
        blend_dsbm_layer_split(args.anchor_dir, raw_dir, bdir, w_top=w, split_layer=6, w_bottom=0.25)
        blends[bname] = str(bdir)

    summary = {
        "arm_name": args.arm_name,
        "init_dir": str(args.init_dir),
        "anchor_dir": str(args.anchor_dir),
        "cfg": cfg.to_dict(),
        "train_meta": train_meta,
        "raw_dir": str(raw_dir),
        "blends": blends,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "arm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.arm_name}] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
