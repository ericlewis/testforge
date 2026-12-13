#!/usr/bin/env python3
"""Evaluate frozen-backbone ablation arms on BOTH `fixed-3k.jsonl.gz` (DI 0.3) and `OOD-NewDomains-v1`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Step 4 frozen-backbone Herb-R ablation arms.")
    ap.add_argument("--ablation-root", type=Path, default=Path("/root/runs/ablation_frozen_v1"))
    ap.add_argument("--out-json", type=Path, default=Path("/root/runs/ablation_frozen_v1/ablation_summary.json"))
    ap.add_argument("--arms", nargs="+", default=["H2_T1", "H3_T2", "H4_T4", "H4_unshared_T4"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    # 1. Run OOD-NewDomains-v1 in parallel across GPUs 0..len(arms)-1
    ood_procs = []
    for g, arm in enumerate(args.arms):
        bdir = args.ablation_root / arm
        out_ood = args.ablation_root / f"ood_{arm}.json"
        cmd = [
            sys.executable,
            "/root/testforge/scripts/eval_ood_new_domains.py",
            "--bundle", str(bdir),
            "--ood-path", "/root/data/ood_new_domains_v1.jsonl.gz",
            "--out-json", str(out_ood),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["PYTHONPATH"] = "/root/testforge/src"
        ood_procs.append((arm, subprocess.Popen(cmd, env=env)))

    for arm, p in ood_procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"OOD eval failed for {arm}: rc={rc}")

    # 2. Run official 8-GPU fixed-3k DI 0.3 for each arm sequentially (~30s each)
    summary = {"arms": {}}
    # Load H0 baseline if available
    h0_ood_p = Path("/root/runs/h0_ood_new_domains_v1.json")
    h0_3k_p = Path("/root/runs/screen3k_soup_s8_s6all_15/scores.json")
    if h0_ood_p.exists() and h0_3k_p.exists():
        s3 = json.loads(h0_3k_p.read_text())
        o3 = json.loads(h0_ood_p.read_text())
        areas = {a["id"]: round(a["skill"] * 100.0, 2) for a in s3["areas"]}
        summary["arms"]["H0_baseline"] = {
            "fixed3k_di": s3["decision_index"],
            "fixed3k_raw": s3["raw_index"],
            "fixed3k_areas": areas,
            "ood_acc": o3["overall_acc"],
            "ood_ece": o3["ece"],
            "ood_per_family": o3["per_family_acc"],
            "combined_score": round(0.7 * s3["decision_index"] + 0.3 * o3["overall_acc"], 2),
        }

    for arm in args.arms:
        bdir = args.ablation_root / arm
        out_3k = args.ablation_root / f"screen3k_{arm}"
        cmd = [
            sys.executable,
            "/root/testforge/scripts/run_di03_8gpu_official.py",
            "--suite-dir", "/root/data/di03_suite",
            "--kit-dir", "/root/decision-index",
            "--out-dir", str(out_3k),
            "--model", str(bdir),
            "--revision", "83c0e0728b6d7d92aea4f4715a8feb7f126836fd",
            "--release-tag", f"ablation-{arm}",
            "--engine", "testforge.eval.di_herb_v2_engine:HerbV2Engine",
            "--max-seq-len", "32768",
            "--gpus", "8",
            "--rows-file", "/root/data/fixed-3k.jsonl.gz",
            "--compact",
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = "/root/testforge:/root/testforge/src:/root/decision-index"
        env["HERB_V2_BUNDLE"] = str(bdir)
        subprocess.run(cmd, env=env, check=True)

        s3 = json.loads((out_3k / "scores.json").read_text())
        o3 = json.loads((args.ablation_root / f"ood_{arm}.json").read_text())
        areas = {a["id"]: round(a["skill"] * 100.0, 2) for a in s3["areas"]}
        summary["arms"][arm] = {
            "fixed3k_di": s3["decision_index"],
            "fixed3k_raw": s3["raw_index"],
            "fixed3k_areas": areas,
            "ood_acc": o3["overall_acc"],
            "ood_ece": o3["ece"],
            "ood_per_family": o3["per_family_acc"],
            "combined_score": round(0.7 * s3["decision_index"] + 0.3 * o3["overall_acc"], 2),
        }

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
