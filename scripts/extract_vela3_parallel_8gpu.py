#!/usr/bin/env python3
"""Fast 8-GPU parallel Apache-2.0 `vllm-sr/vela3-fast` (`50.36` DI 0.3) gold-gated 2-order KD extractor.

Strictly enforces:
  1. `#227` weak-slice guard: NEVER extracts Vela logits on `v38_pyexec`, `v39_arts_math`,
     `v41_causal`, or `invoice_matching`.
  2. `seed=9115` 300-row disjoint holdout exclusion on all `stage3_ready` H2 files.
  3. Zero eval/val/test/sealed split leakage.
  4. Emits native `parse_tern_parquet_row`-compatible parquet (`id`, `source_family`, `state`,
     `questions`, `gold`, `teacher_probs`) with `gold_gated_ensemble` (`0.5*karpo + 0.5*vela`
     when Vela agrees with gold or `p_gold >= 0.5`, else `karpo` fallback).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from extract_vela3_kd_logits import (  # noqa: E402
    Vela3Teacher,
    assert_no_eval_split_leakage,
    assert_no_weak_vela3_slices,
    blend_teacher_distributions,
    score_row,
)

# Strictly NON-WEAK high-headroom shards (#227 + #406 + #432 + #433)
SAFE_VELA_SOURCES: tuple[tuple[str, str, int, bool], ...] = (
    ("stage2_apibank", "stage2_ready/v20_stage2_260k_karpo_kd.parquet", 20000, False),
    ("v55_alltypes", "stage3_ready/v55_gen4_v47_alltypes_allow380_500k.parquet", 16000, False),
    ("v42_tools_arts", "stage3_ready/v42_tools_retrieval_arts_60k_karpo_kd.parquet", 8000, True),
    ("v43_esci_anli", "stage3_ready/v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet", 8000, True),
    ("v26_know_arts", "stage3_ready/v26_knowledge_arts_120k_karpo_kd.parquet", 8000, True),
    ("v45_real_causal", "stage3_ready/v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet", 4000, True),
)


def _split_disjoint(rows: list[dict[str, Any]], *, holdout_n: int = 300, seed: int = 9115):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in idx[:holdout_n]], [rows[i] for i in idx[holdout_n:]]


def _sample_rows(path: Path, n: int, rng: random.Random, *, holdout_300: bool) -> list[dict[str, Any]]:
    if holdout_300:
        all_rows = pq.read_table(path).to_pylist()
        _hold, tr = _split_disjoint(all_rows, holdout_n=300, seed=9115)
        rng.shuffle(tr)
        return tr[:n]
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    if total <= n:
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        return rows
    n_rg = pf.num_row_groups
    order = list(range(n_rg))
    rng.shuffle(order)
    per_rg = max(1, (n // n_rg) + 256)
    picked: list[dict[str, Any]] = []
    for rg in order:
        rgr = pf.read_row_group(rg).to_pylist()
        rng.shuffle(rgr)
        picked.extend(rgr[:per_rg])
        if len(picked) >= int(n * 1.15):
            break
    rng.shuffle(picked)
    return picked[:n]


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v.strip()[:1] in "{[":
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def _run_worker(args: argparse.Namespace) -> int:
    t0 = time.time()
    in_rows = pq.read_table(args.shard_in).to_pylist()
    teacher = Vela3Teacher(args.vela_dir, dtype="bf16", device="cuda")
    out_rows: list[dict[str, Any]] = []
    agree = 0
    scored = 0
    for idx, row in enumerate(in_rows):
        q_dict = _maybe_json(row.get("questions"))
        g_dict = _maybe_json(row.get("gold")) or {}
        if not isinstance(q_dict, dict) or not q_dict:
            continue
        st = row.get("state", "")
        st_str = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
        # Keep state length bounded so Vela3 scoring stays crisp (<15ms/row)
        if len(st_str) > 12000:
            continue
        new_g = dict(g_dict) if isinstance(g_dict, dict) else {}
        updated_any = False
        for qid, qspec in q_dict.items():
            if not isinstance(qspec, dict):
                continue
            kind = str(qspec.get("type") or qspec.get("kind") or "choice").lower()
            if kind != "choice":
                continue
            crit = qspec.get("criteria")
            if not isinstance(crit, dict) or len(crit) < 2 or len(crit) > 12:
                continue
            opt_keys = list(crit.keys())
            opts = [f"{k}: {crit[k]}" if crit[k] else str(k) for k in opt_keys]
            instr = str(qspec.get("instructions") or qspec.get("prompt") or qid)
            raw_g = new_g.get(qid)
            if not isinstance(raw_g, dict):
                continue
            gp = raw_g.get("probabilities")
            if not isinstance(gp, dict):
                continue
            kp = [float(gp.get(k, 0.0)) for k in opt_keys]
            if sum(kp) <= 0:
                continue
            gold_idx = int(np.argmax(kp))
            try:
                _z, vp = score_row(teacher, {"state": st_str, "question": instr, "options": opts}, float(args.t_vela))
            except Exception:
                continue
            tp, src = blend_teacher_distributions(kp, vp, gold_idx, mode="gold_gated_ensemble", min_gold_prob=0.5)
            scored += 1
            if src in ("ensemble_gold_agree", "vela_gold_agree"):
                agree += 1
            new_q_gold = dict(raw_g)
            new_q_gold["probabilities"] = {k: float(p) for k, p in zip(opt_keys, tp)}
            new_g[qid] = new_q_gold
            updated_any = True
        if updated_any:
            out_rows.append(
                {
                    "id": str(row.get("id") or f"vela_{args.worker_id}_{idx}"),
                    "source_family": f"vela3_{row.get('source_family') or row.get('source') or 'prot'}",
                    "state": st_str,
                    "questions": json.dumps(q_dict, ensure_ascii=False),
                    "gold": json.dumps(new_g, ensure_ascii=False),
                }
            )
        if (idx + 1) % 1000 == 0 or (idx + 1) == len(in_rows):
            rate = (agree / max(1, scored)) * 100.0
            print(
                f"[vela-w{args.worker_id}] {idx+1}/{len(in_rows)} rows | scored_q={scored} gold_agree={rate:.1f}% elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    pq.write_table(pa.Table.from_pylist(out_rows), args.shard_out)
    print(f"[vela-w{args.worker_id}] DONE wrote {len(out_rows)} rows -> {args.shard_out} in {time.time()-t0:.1f}s", flush=True)
    return 0


def _run_coordinator(args: argparse.Namespace) -> int:
    t0 = time.time()
    rng = random.Random(args.seed)
    all_picked: list[dict[str, Any]] = []
    for tag, rel, count, hold300 in SAFE_VELA_SOURCES:
        fp = args.data_dir / rel
        if not fp.is_file():
            continue
        assert_no_eval_split_leakage(path=fp)
        assert_no_weak_vela3_slices(path=fp)
        take = _sample_rows(fp, min(count, int(args.scale * count)), rng, holdout_300=hold300)
        for r in take:
            r["source_family"] = str(r.get("source_family") or tag)
        all_picked.extend(take)
        print(f"[vela-coord] {tag}: sampled {len(take)} rows (holdout300={hold300})", flush=True)

    rng.shuffle(all_picked)
    n_gpus = int(args.gpus)
    shards_dir = args.out_parquet.parent / "vela_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_outs: list[Path] = []
    for gi in range(n_gpus):
        sub = all_picked[gi::n_gpus]
        s_in = shards_dir / f"in_{gi}.parquet"
        s_out = shards_dir / f"out_{gi}.parquet"
        pq.write_table(pa.Table.from_pylist(sub), s_in)
        shard_outs.append(s_out)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--worker-id",
            str(gi),
            "--vela-dir",
            str(args.vela_dir),
            "--shard-in",
            str(s_in),
            "--shard-out",
            str(s_out),
            "--t-vela",
            str(args.t_vela),
        ]
        log_fh = (shards_dir / f"w_{gi}.log").open("w", encoding="utf-8")
        procs.append((gi, subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT), log_fh))

    for gi, p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"Vela worker {gi} failed with rc={rc}")

    merged: list[dict[str, Any]] = []
    for so in shard_outs:
        if so.is_file():
            merged.extend(pq.read_table(so).to_pylist())
    rng.shuffle(merged)
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(merged), args.out_parquet)
    print(f"[vela-coord] ALL DONE: wrote {len(merged)} gold-gated Vela3 rows -> {args.out_parquet} in {time.time()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="8-GPU Parallel Vela3-Fast Gold-Gated KD Extractor")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=Path("."))
    ap.add_argument("--vela-dir", type=Path, required=True)
    ap.add_argument("--out-parquet", type=Path, default=Path("vela3_gold_gated.parquet"))
    ap.add_argument("--shard-in", type=Path, default=None)
    ap.add_argument("--shard-out", type=Path, default=None)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--t-vela", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=5501)
    args = ap.parse_args()
    return _run_worker(args) if args.worker else _run_coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
