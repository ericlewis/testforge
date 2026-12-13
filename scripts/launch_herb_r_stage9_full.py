#!/usr/bin/env python3
"""Stage-9 Full-Backbone `Herb-R` Training Launcher for Seeds 901/902 (C1 A100) and 903/904 (C2 RTX 5090)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch full-unfrozen Herb-R training seed across 8 GPUs.")
    ap.add_argument("--init-model", required=True, help="Winning Step-4 frozen-backbone Herb-R bundle")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=901)
    ap.add_argument("--profile", choices=["kd_heavy", "kd_medium", "know_proc", "lang_arts"], default="kd_heavy")
    ap.add_argument("--recurrence-steps", type=int, default=2)
    ap.add_argument("--recurrence-dim", type=int, default=512)
    ap.add_argument("--recurrence-heads", type=int, default=8)
    ap.add_argument("--recurrence-ffn-dim", type=int, default=1024)
    ap.add_argument("--unshared-recurrence", action="store_true")
    ap.add_argument("--deep-sup-weights", default="0.25,1.0")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--max-tokens-per-batch", type=int, default=20480)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--master-port", type=int, default=29521)
    args = ap.parse_args()

    # Check GLiDE-9B scored files vs clean fallback
    def _pick(glide_name: str, clean_name: str) -> str:
        gp = Path("/root/data/stage9_glide") / glide_name
        return str(gp if gp.exists() and gp.stat().st_size > 1_000_000 else Path("/root/data/stage9_clean") / clean_name)

    def _pick_sm() -> str:
        sp = Path("/root/data/stage9_clean/v36_universal_statemachine_96k_scored.jsonl")
        return str(sp if sp.exists() and sp.stat().st_size > 1_000_000 else Path("/root/data/stage9_clean/v36_universal_statemachine_96k_clean.jsonl"))

    w_know = "1.25" if args.profile == "know_proc" else "1.0"
    w_arts = "1.25" if args.profile == "lang_arts" else "1.0"

    inputs = [
        f"{_pick('v36_code_glide.jsonl', 'v36_code_causal_logic_64k_clean.jsonl')}::{w_know}",
        f"{_pick('v37_arts_glide.jsonl', 'v37_arts_knowledge_prog_80k_clean.jsonl')}::{w_arts}",
        f"{_pick('v45_real_glide.jsonl', 'v45_real_causal_halluc_math_irony_pref_60k_karpo_kd_clean.jsonl')}::{w_know}",
        f"{_pick('v43_real_glide.jsonl', 'v43_real_esci_anli_hella_wino_arts_60k_karpo_kd_clean.jsonl')}::{w_arts}",
        f"{_pick('v41_musr_glide.jsonl', 'v41_causal_clinical_sarcasm_musr_60k_karpo_kd_clean.jsonl')}::{w_know}",
        f"/root/data/stage9_clean/v42_tools_retrieval_arts_60k_karpo_kd_clean.jsonl::{w_arts}",
        f"/root/data/stage9_clean/v38_pyexec_32k_karpo_kd_clean.jsonl::{w_know}",
        "/root/data/stage9_clean/v39_arts_math_60k_karpo_kd_clean.jsonl::1.0",
        "/root/data/stage9_clean/v26_knowledge_arts_120k_karpo_kd_clean.jsonl:80000:1.0",
        f"/root/data/stage9_clean/v21_longctx_16k_32k_karpo_kd_clean.jsonl::{w_arts}",
        f"{_pick_sm()}:4000:1.0",
        "/root/data/stage9_clean/v55_gen4_v47_alltypes_allow380_500k_clean.jsonl:160000:1.0",
        f"/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl:90000:{w_arts}",
        "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl:60000:1.0",
        f"/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl:96000:{w_know}",
    ]

    extra_proc = Path("/root/data/stage9_clean/proc_cf_extra_64k_raw_clean.jsonl")
    if extra_proc.exists():
        inputs.append(f"{extra_proc}:64000:{w_know}")

    prof_cfg = {
        "kd_heavy": ("3.5e-5", "1.5e-4", "0.75", "1.5", "100"),
        "kd_medium": ("2.5e-5", "1.0e-4", "0.70", "1.25", "50"),
        "know_proc": ("3.5e-5", "1.5e-4", "0.65", "1.5", "50"),
        "lang_arts": ("2.5e-5", "1.0e-4", "0.60", "1.25", "50"),
    }[args.profile]
    enc_lr, head_lr, alpha_kd, kd_temp, head_warm = prof_cfg

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={args.gpus}",
        f"--master_port={args.master_port}",
        "/root/testforge/scripts/train_herb150m_v2.py",
        "--arch", "herb_r",
        "--init-model", args.init_model,
        "--use-scalar-mix",
        "--recurrence-steps", str(args.recurrence_steps),
        "--recurrence-dim", str(args.recurrence_dim),
        "--recurrence-heads", str(args.recurrence_heads),
        "--recurrence-ffn-dim", str(args.recurrence_ffn_dim),
        "--deep-sup-weights", args.deep_sup_weights,
        "--encoder-lr", enc_lr,
        "--head-lr", head_lr,
        "--alpha-kd", alpha_kd,
        "--kd-temp", kd_temp,
        "--head-warmup-steps", head_warm,
        "--option-shuffle-prob", "0.5",
        "--epochs", "1",
        "--max-len", str(args.max_len),
        "--max-tokens-per-batch", str(args.max_tokens_per_batch),
        "--max-batch-size", "32",
        "--grad-accum", str(args.grad_accum),
        "--gradient-checkpointing",
        "--save-every-steps", "1000",
        "--seed", str(args.seed),
        "--log-every", "50",
        "--out-dir", str(args.out_dir),
        "--inputs", *inputs,
    ]
    if args.unshared_recurrence:
        cmd.append("--unshared-recurrence")

    env = dict(os.environ)
    env["PYTHONPATH"] = "/root/testforge/src"
    print("RUNNING:", " ".join(cmd[:16]), "...", flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
