#!/usr/bin/env python3
"""Launch Stage-14 Dual-Arm Herb-R T=2 DDP training (`b1_frozen`, `b2_unfrozen`, `arm_a_pure`)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


_B1_INPUTS = [
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl::0.65",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl::0.50",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_home_pop_v3_scored.jsonl::0.40",
    "/root/data/stage10_glide/stage10_public_train_glide.jsonl::0.30",
    "/root/data/stage9_glide/v43_real_glide.jsonl::0.35",
    "/root/data/stage9_glide/v45_real_glide.jsonl::0.35",
    "/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl::0.40",
]

_B2_INPUTS = _B1_INPUTS + [
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_core_karpo_kd_scored.jsonl::0.15",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_research_kd_full_scored.jsonl::0.15",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_commercial_scored.jsonl::0.15",
]

_ARM_A_INPUTS = [
    "/root/data/stage14_scored/stage14_nonleak_cladder_vela.jsonl::1.5",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl::0.85",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl::0.65",
    "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_home_pop_v3_scored.jsonl::0.60",
    "/root/data/stage10_glide/stage10_public_train_glide.jsonl::0.35",
    "/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl::0.30",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch Stage-14 Herb-R T=2 training.")
    ap.add_argument("--phase", choices=["b1_frozen", "b2_unfrozen", "arm_a_pure"], required=True)
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--encoder-lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1401)
    ap.add_argument("--gpus", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "b1_frozen":
        enc_lr = 0.0 if args.encoder_lr is None else args.encoder_lr
        hd_lr = 1.5e-4 if args.head_lr is None else args.head_lr
        inputs = _B1_INPUTS
        extra_flags = ["--freeze-backbone", "--freeze-base-head"]
        save_every = 0
    elif args.phase == "b2_unfrozen":
        enc_lr = 8.0e-6 if args.encoder_lr is None else args.encoder_lr
        hd_lr = 4.0e-5 if args.head_lr is None else args.head_lr
        inputs = _B2_INPUTS
        extra_flags = ["--gradient-checkpointing"]
        save_every = 1000
    else:
        enc_lr = 2.0e-5 if args.encoder_lr is None else args.encoder_lr
        hd_lr = 8.0e-5 if args.head_lr is None else args.head_lr
        inputs = _ARM_A_INPUTS
        extra_flags = ["--gradient-checkpointing"]
        save_every = 1000

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={args.gpus}",
        "--standalone",
        "/root/testforge/scripts/train_herb150m_v2.py",
        "--init-model", str(args.init_model),
        "--out-dir", str(args.out_dir),
        "--arch", "herb_r",
        "--use-scalar-mix",
        "--recurrence-steps", "2",
        "--recurrence-dim", "512",
        "--recurrence-heads", "8",
        "--recurrence-ffn-dim", "1024",
        "--deep-sup-weights", "0.25,1.0",
        "--option-shuffle-prob", "0.0",
        "--epochs", "1",
        "--max-len", "16384",
        "--max-tokens-per-batch", "16384",
        "--max-batch-size", "16",
        "--grad-accum", "2",
        "--encoder-lr", str(enc_lr),
        "--head-lr", str(hd_lr),
        "--alpha-kd", "0.70",
        "--kd-temp", "1.25",
        "--save-every-steps", str(save_every),
        "--seed", str(args.seed),
        *extra_flags,
        "--inputs",
        *inputs,
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", "/root/testforge:/root/testforge/src")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(f"[LAUNCH_STAGE14:{args.phase}]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
