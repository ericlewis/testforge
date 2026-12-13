#!/usr/bin/env python3
"""Train Arm A Control (`Herb-150M` `state_first + HybridSetAttentionHead`) via `train_lwf_arm`."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.training.lwf_lab import LwFTrainConfig, train_lwf_arm


def _row_to_lwf_format(r: Mapping[str, Any]) -> dict[str, Any] | None:
    state = r.get("state")
    if state is None:
        return None
    if "questions" in r and "gold" in r:
        return dict(r)
    instr = r.get("instructions") or r.get("question")
    crit = r.get("criteria") or r.get("options")
    gold = r.get("gold")
    if instr is None or crit is None or gold is None:
        return None
    kind = str(r.get("kind") or r.get("type") or "choice").lower()
    if kind == "noul":
        qspec = {"type": "noul", "instructions": str(instr)}
        if isinstance(crit, dict):
            qspec["criteria"] = crit
        gval = "yes" if str(gold).lower() in ("yes", "true", "1") else "no"
    else:
        qspec = {"type": kind, "instructions": str(instr), "criteria": crit}
        gval = str(gold)
    out = {"state": state, "questions": {"q0": qspec}, "gold": {"q0": gval}}
    if r.get("teacher_probs"):
        out["teacher_probs"] = {"q0": r["teacher_probs"]}
    return out


def _load_spec(spec: str, rng: random.Random) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    parts = spec.split(":")
    path = Path(parts[0]).expanduser()
    cap = int(parts[1]) if len(parts) > 1 and parts[1] else None
    rows: list[dict[str, Any]] = []
    if ".parquet" in path.suffixes or path.suffix == ".parquet":
        tbl = pq.read_table(str(path)).to_pylist()
        if cap and len(tbl) > cap:
            rng.shuffle(tbl)
            tbl = tbl[:cap]
        for r in tbl:
            conv = _row_to_lwf_format(r)
            if conv is not None:
                rows.append(conv)
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            buf = [json.loads(l) for l in fh if l.strip()]
        if cap and len(buf) > cap:
            rng.shuffle(buf)
            buf = buf[:cap]
        for r in buf:
            conv = _row_to_lwf_format(r)
            if conv is not None:
                rows.append(conv)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="ericlewis/herb-150m")
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--replay", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--encoder-lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--beta-lwf", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t_rows = []
    for s in args.targets:
        t_rows.extend(_load_spec(s, rng))
    r_rows = []
    for s in args.replay:
        r_rows.extend(_load_spec(s, rng))
    rng.shuffle(t_rows)
    rng.shuffle(r_rows)

    cfg = LwFTrainConfig(
        max_steps=args.max_steps,
        batch_size=16,
        grad_accum=2,
        max_seq_len=args.max_seq_len,
        max_tokens_per_batch=16384,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        llrd=0.72,
        slice_upsample_ratio=0.55,
        beta_lwf=args.beta_lwf,
        gradient_checkpointing=True,
        ema_mode="edm2",
        seed=args.seed,
    )
    res = train_lwf_arm(args.base_model, t_rows, r_rows, cfg, args.out_dir)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
