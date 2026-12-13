#!/usr/bin/env python3
"""8-GPU high-throughput gold-gated teacher soft-label extractor using Vela 3.1 DecisionEncoder.

Reads `.jsonl` / `.jsonl.gz` (already decontaminated!), shards deterministically across
`N` GPUs (`CUDA_VISIBLE_DEVICES=i`), encodes questions in large chunks, and evaluates batched
length-bucketed forward passes under `--token-budget` (20x+ faster than row-by-row inference).

Gold-gating & blending rule per question:
  1. Compute `p_vela` from teacher logits (`DecisionEncoder.forward_recs`).
  2. If existing `teacher_probs` (`p_prior`) is present on the row, blend:
     `p_blend = normalize(w_vela * p_vela + (1 - w_vela) * p_prior)` (default `w_vela=0.65`).
  3. If ground-truth `gold` is present for that question:
     - If `p_blend[gold] >= gold_gate` (default `0.15`), keep `p_blend` as `teacher_probs`.
     - If `p_blend[gold] < gold_gate`, drop `teacher_probs` (`None`) so pure `gold` CE trains.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping


def _normalize_q_for_vela(qspec: Mapping[str, Any]) -> dict[str, Any] | None:
    raw_type = qspec.get("type", qspec.get("kind", "choice"))
    qtype = str(raw_type or "choice").strip().lower()
    if qtype == "verify":
        qtype = "noul"
    if qtype not in ("choice", "noul"):
        # Map set/score with dict/list criteria as choice if possible
        if qtype in ("set", "score"):
            qtype = "choice"
        else:
            return None
    instr = qspec.get("instructions") if qspec.get("instructions") is not None else qspec.get("question")
    if instr is None:
        instr = ""
    crit = qspec.get("criteria")
    if crit is None:
        crit = qspec.get("options")
    if crit is None:
        crit = qspec.get("levels")
    if qtype == "noul":
        return {"type": "noul", "instructions": instr, "criteria": crit if isinstance(crit, Mapping) else {"true": "", "false": ""}}
    if isinstance(crit, list):
        crit = {str(x): "" for x in crit}
    if not isinstance(crit, Mapping) or len(crit) < 2:
        return None
    return {"type": "choice", "instructions": instr, "criteria": {str(k): v for k, v in crit.items()}}


def _unpack_gold(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, Mapping):
        for k in ("choice", "answer", "gold", "label", "value", "noul"):
            if k in v and v[k] is not None:
                v = v[k]
                break
        else:
            return None
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def _norm_gold_key(gold: str | None, qtype: str, names: list[str]) -> str | None:
    if gold is None:
        return None
    if gold in names:
        return gold
    if qtype == "noul":
        lo = gold.strip().lower()
        if lo in ("true", "1", "yes") and "yes" in names:
            return "yes"
        if lo in ("false", "0", "no") and "no" in names:
            return "no"
    return None


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def _extract_prior_probs(tp: Any, qtype: str, names: list[str]) -> dict[str, float] | None:
    if isinstance(tp, Mapping):
        vals = {}
        tot = 0.0
        for nm in names:
            if qtype == "noul" and nm == "yes":
                v = tp.get("yes", tp.get("true", tp.get("True")))
            elif qtype == "noul" and nm == "no":
                v = tp.get("no", tp.get("false", tp.get("False")))
            else:
                v = tp.get(nm)
            fv = max(0.0, float(v)) if v is not None else 0.0
            vals[nm] = fv
            tot += fv
        if tot > 1e-6:
            return {k: v / tot for k, v in vals.items()}
    elif isinstance(tp, list) and len(tp) == len(names):
        fv = [max(0.0, float(x)) for x in tp]
        tot = sum(fv)
        if tot > 1e-6:
            return {k: v / tot for k, v in zip(names, fv)}
    return None


def _run_worker(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(args.teacher_dir))
    from vela3_encoder import DecisionEncoder, Unsupported  # type: ignore

    dec = DecisionEncoder.load(args.teacher_dir, max_len=args.max_len, token_budget=args.token_budget)

    opener = gzip.open if args.input.suffix == ".gz" else open
    rank = int(args.rank)
    world = int(args.world_size)

    rows_buf: list[dict[str, Any]] = []
    out_handle = args.out.open("w", encoding="utf-8")
    t0 = time.perf_counter()
    n_rows = 0
    n_q_scored = 0
    n_q_kept_kd = 0
    n_q_gated_out = 0
    n_q_unsup = 0

    def _flush() -> None:
        nonlocal n_q_scored, n_q_kept_kd, n_q_gated_out, n_q_unsup
        if not rows_buf:
            return
        recs: list[dict[str, Any]] = []
        meta: list[tuple[int, str | None, str, str | None, Any]] = []
        # tuple: (row_idx_in_buf, qk_or_None_for_flat, qtype, gold_key, prior_tp)

        for ridx, row in enumerate(rows_buf):
            state = _parse_json_maybe(row.get("state"))
            if "questions" in row and row["questions"] is not None:
                qs = _parse_json_maybe(row["questions"])
                gmap = _parse_json_maybe(row.get("gold"))
                if not isinstance(gmap, Mapping):
                    gmap = _parse_json_maybe(row.get("expected"))
                if not isinstance(gmap, Mapping):
                    gmap = {}
                tpmap = _parse_json_maybe(row.get("teacher_probs"))
                if not isinstance(tpmap, Mapping):
                    tpmap = {}
                if not isinstance(qs, Mapping):
                    continue
                st_ids = None
                for qk, qraw in qs.items():
                    if not isinstance(qraw, Mapping):
                        continue
                    qn = _normalize_q_for_vela(qraw)
                    if qn is None:
                        continue
                    try:
                        rec = dec.encode(state, qn, state_ids=st_ids)
                        if st_ids is None:
                            # encode first non-question prefix length not trivial to reuse safely across types if json/str differs
                            pass
                    except Unsupported:
                        n_q_unsup += 1
                        continue
                    except Exception:
                        n_q_unsup += 1
                        continue
                    gstr = _norm_gold_key(_unpack_gold(gmap.get(qk)), qn["type"], rec["names"])
                    prior = _extract_prior_probs(tpmap.get(qk), qn["type"], rec["names"])
                    recs.append(rec)
                    meta.append((ridx, str(qk), qn["type"], gstr, prior))
            else:
                qspec = row.get("question") if isinstance(row.get("question"), Mapping) else {
                    "type": row.get("kind", row.get("type", "choice")),
                    "instructions": row.get("instructions") if row.get("instructions") is not None else row.get("question"),
                    "criteria": row.get("criteria") if row.get("criteria") is not None else (row.get("options") or row.get("levels")),
                }
                qn = _normalize_q_for_vela(qspec)
                if qn is None:
                    continue
                try:
                    rec = dec.encode(state, qn)
                except Unsupported:
                    n_q_unsup += 1
                    continue
                except Exception:
                    n_q_unsup += 1
                    continue
                gstr = _norm_gold_key(_unpack_gold(row.get("gold")), qn["type"], rec["names"])
                prior = _extract_prior_probs(_parse_json_maybe(row.get("teacher_probs")), qn["type"], rec["names"])
                recs.append(rec)
                meta.append((ridx, None, qn["type"], gstr, prior))

        probs_list = dec.forward_recs(recs) if recs else []
        nested_tps: dict[int, dict[str, Any]] = {}
        flat_tps: dict[int, Any] = {}

        for rec, m, probs in zip(recs, meta, probs_list):
            if probs is None:
                continue
            ridx, qk, qtype, gstr, prior = m
            n_q_scored += 1
            p_vela = {nm: float(p) for nm, p in zip(rec["names"], probs)}
            if prior is not None and args.prior_weight > 0.0:
                wv = 1.0 - float(args.prior_weight)
                wp = float(args.prior_weight)
                blended = {nm: wv * p_vela[nm] + wp * prior.get(nm, 0.0) for nm in rec["names"]}
                tot = sum(blended.values()) or 1.0
                blended = {nm: round(v / tot, 6) for nm, v in blended.items()}
            else:
                blended = {nm: round(v, 6) for nm, v in p_vela.items()}

            if gstr is not None and blended.get(gstr, 0.0) < args.gold_gate:
                n_q_gated_out += 1
                final_tp = None
            else:
                n_q_kept_kd += 1
                final_tp = blended

            if qk is None:
                flat_tps[ridx] = final_tp
            else:
                if final_tp is not None:
                    nested_tps.setdefault(ridx, {})[qk] = final_tp

        for ridx, row in enumerate(rows_buf):
            if "questions" in row and row["questions"] is not None:
                if ridx in nested_tps and nested_tps[ridx]:
                    row["teacher_probs"] = nested_tps[ridx]
                else:
                    # Drop stale corrupted teacher_probs if all gated out & no gold? No, keep only non-gated!
                    row["teacher_probs"] = nested_tps.get(ridx)
            else:
                if ridx in flat_tps:
                    row["teacher_probs"] = flat_tps[ridx]
            out_handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        rows_buf.clear()

    with opener(args.input, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if args.limit and n_rows >= args.limit:
                break
            if idx % world != rank:
                continue
            if not line.strip():
                continue
            rows_buf.append(json.loads(line))
            n_rows += 1
            if len(rows_buf) >= args.chunk_rows:
                _flush()
                if rank == 0 and n_rows % 5000 < args.chunk_rows:
                    dt = time.perf_counter() - t0
                    print(
                        f"[SCORE rank=0] rows={n_rows:,} q_scored={n_q_scored:,} "
                        f"kd_kept={n_q_kept_kd:,} gated_out={n_q_gated_out:,} unsup={n_q_unsup:,} "
                        f"rate={n_rows / max(dt, 1e-6):.1f} rows/s",
                        flush=True,
                    )
    _flush()
    out_handle.close()
    dt = time.perf_counter() - t0
    print(json.dumps({
        "rank": rank,
        "rows": n_rows,
        "q_scored": n_q_scored,
        "kd_kept": n_q_kept_kd,
        "gated_out": n_q_gated_out,
        "unsup": n_q_unsup,
        "elapsed_s": round(dt, 2),
    }), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="8-GPU batched gold-gated Vela 3.1 teacher KD extractor.")
    ap.add_argument("--teacher-dir", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--token-budget", type=int, default=49152)
    ap.add_argument("--chunk-rows", type=int, default=256)
    ap.add_argument("--prior-weight", type=float, default=0.35, help="Weight on prior Karpo teacher_probs when present")
    ap.add_argument("--gold-gate", type=float, default=0.15, help="Min p_blend[gold] to keep teacher_probs vs pure gold CE")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-rank row limit for tests")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world-size", type=int, default=1, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        return _run_worker(args)

    shard_dir = args.out.parent / f".shards_{args.out.stem}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [shard_dir / f"part_{r:02d}.jsonl" for r in range(args.gpus)]
    procs: list[tuple[int, subprocess.Popen[str]]] = []
    for r in range(args.gpus):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--rank",
            str(r),
            "--world-size",
            str(args.gpus),
            "--teacher-dir",
            str(args.teacher_dir),
            "--input",
            str(args.input),
            "--out",
            str(shard_paths[r]),
            "--max-len",
            str(args.max_len),
            "--token-budget",
            str(args.token_budget),
            "--chunk-rows",
            str(args.chunk_rows),
            "--prior-weight",
            str(args.prior_weight),
            "--gold-gate",
            str(args.gold_gate),
        ]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(r)
        procs.append((r, subprocess.Popen(cmd, env=env, text=True)))

    failed = []
    for r, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((r, rc))
    if failed:
        raise RuntimeError(f"Scoring workers failed: {failed}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    with args.out.open("w", encoding="utf-8") as out_f:
        for sp in shard_paths:
            with sp.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    out_f.write(line)
                    total_lines += 1
            sp.unlink(missing_ok=True)
    try:
        shard_dir.rmdir()
    except OSError:
        pass
    print(json.dumps({"out": str(args.out), "rows_written": total_lines}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
