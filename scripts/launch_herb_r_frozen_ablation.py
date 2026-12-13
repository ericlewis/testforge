#!/usr/bin/env python3
"""Run 4 parallel 2-GPU frozen-backbone Herb-R ablation arms + eval on fixed-3k & OOD-NewDomains-v1."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch H2/H3/H4/H4_unshared frozen-backbone ablations across 8 GPUs.")
    ap.add_argument("--init-model", default="/root/runs/herb150m_v2_final")
    ap.add_argument("--out-root", type=Path, default=Path("/root/runs/ablation_frozen_v1"))
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    # Matched ~160k balanced subset (zero eval contamination)
    inputs = [
        "/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl:36000:1.0",
        "/root/data/stage9_clean/v45_real_causal_halluc_math_irony_pref_60k_karpo_kd_clean.jsonl:24000:1.0",
        "/root/data/stage9_clean/v43_real_esci_anli_hella_wino_arts_60k_karpo_kd_clean.jsonl:24000:1.0",
        "/root/data/stage9_clean/v41_causal_clinical_sarcasm_musr_60k_karpo_kd_clean.jsonl:20000:1.0",
        "/root/data/stage9_clean/v42_tools_retrieval_arts_60k_karpo_kd_clean.jsonl:16000:1.0",
        "/root/data/stage9_clean/v38_pyexec_32k_karpo_kd_clean.jsonl:12000:1.0",
        "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl:16000:1.0",
        "/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl:12000:1.0",
    ]

    arms = [
        ("H2_T1", "0,1", 29511, ["--recurrence-steps", "1", "--recurrence-dim", "512", "--recurrence-heads", "8", "--recurrence-ffn-dim", "1024", "--deep-sup-weights", "1.0"]),
        ("H3_T2", "2,3", 29512, ["--recurrence-steps", "2", "--recurrence-dim", "512", "--recurrence-heads", "8", "--recurrence-ffn-dim", "1024", "--deep-sup-weights", "0.25,1.0"]),
        ("H4_T4", "4,5", 29513, ["--recurrence-steps", "4", "--recurrence-dim", "512", "--recurrence-heads", "8", "--recurrence-ffn-dim", "1024", "--deep-sup-weights", "0.1,0.2,0.3,1.0"]),
        ("H4_unshared_T4", "6,7", 29514, ["--recurrence-steps", "4", "--recurrence-dim", "384", "--recurrence-heads", "6", "--recurrence-ffn-dim", "768", "--unshared-recurrence", "--deep-sup-weights", "0.1,0.2,0.3,1.0"]),
    ]

    procs = []
    t0 = time.perf_counter()
    for name, gpus, port, extra in arms:
        out_dir = args.out_root / name
        log_f = (args.out_root / f"{name}.log").open("w", encoding="utf-8")
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--nproc_per_node=2",
            f"--master_port={port}",
            "/root/testforge/scripts/train_herb150m_v2.py",
            "--arch", "herb_r",
            "--init-model", args.init_model,
            "--use-scalar-mix",
            "--freeze-backbone",
            "--head-lr", "3e-4",
            "--encoder-lr", "0.0",
            "--epochs", "1",
            "--max-len", "8192",
            "--max-tokens-per-batch", "24576",
            "--max-batch-size", "32",
            "--grad-accum", "2",
            "--option-shuffle-prob", "0.5",
            "--alpha-kd", "0.70",
            "--kd-temp", "1.25",
            "--seed", "900",
            "--log-every", "25",
            "--out-dir", str(out_dir),
            "--inputs", *inputs,
            *extra,
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpus
        env["PYTHONPATH"] = "/root/testforge/src"
        print(f"[LAUNCH] {name} on GPUs={gpus} port={port}", flush=True)
        procs.append((name, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

    bad = []
    for name, p, lf in procs:
        rc = p.wait()
        lf.close()
        print(f"[FINISHED] {name} rc={rc} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
        if rc != 0:
            bad.append((name, rc))
    if bad:
        raise RuntimeError(f"Ablation arms failed: {bad}")
    print(f"[ALL DONE] 4 frozen-backbone ablation arms complete in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
