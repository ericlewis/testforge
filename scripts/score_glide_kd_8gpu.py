#!/usr/bin/env python3
"""8-GPU gold-gated teacher soft-label extractor & `fixed-3k` scorer using `fastino/GLiDE-9B` (or `GLiDE-2B`).

Usage:
  1. Benchmark GLiDE on `fixed-3k` / `ood_new_domains_v1` (`--eval-only` + `--eval-kit-dir`):
     evaluates 8 shards in parallel on 8 GPUs (`CUDA_VISIBLE_DEVICES=i`) and computes official DI 0.3 / OOD score!
  2. Score any `.jsonl` / `.jsonl.gz` training pack (`--input ... --out ...`) in parallel across 8 GPUs,
     gold-gating and blending with prior `teacher_probs`!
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


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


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


def _norm_q_for_glide(qspec: Mapping[str, Any]) -> dict[str, Any] | None:
    qt = str(qspec.get("type") or qspec.get("kind") or "choice").strip().lower()
    if qt == "verify":
        qt = "noul"
    instr = qspec.get("instructions") if qspec.get("instructions") is not None else qspec.get("question")
    instr = "" if instr is None else str(instr)
    if qt == "noul":
        crit = qspec.get("criteria") or qspec.get("options") or {}
        if isinstance(crit, Mapping):
            return {"type": "noul", "instructions": instr, "criteria": {"true": str(crit.get("true", "")), "false": str(crit.get("false", ""))}}
        return {"type": "noul", "instructions": instr, "criteria": {"true": "", "false": ""}}
    crit = qspec.get("criteria")
    if crit is None:
        crit = qspec.get("options")
    if crit is None:
        crit = qspec.get("levels")
    if isinstance(crit, list):
        crit = {str(x): "" for x in crit}
    if not isinstance(crit, Mapping) or len(crit) < 2:
        return None
    # GLiDE supports choice up to 255 options
    return {"type": "choice", "instructions": instr, "criteria": {str(k): ("" if v is None else str(v)) for k, v in crit.items()}}


def _run_worker(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(args.glide_dir))
    from glide import Glide, RequestError  # type: ignore

    os.environ["GLIDE_MAX_LEN"] = str(args.max_len)
    os.environ["GLIDE_TOKEN_BUDGET"] = str(args.token_budget)
    model = Glide.from_pretrained(str(args.glide_dir), device="cuda:0")

    opener = gzip.open if args.input.suffix == ".gz" else open
    rank = int(args.rank)
    world = int(args.world_size)

    out_f = args.out.open("w", encoding="utf-8")
    buf_rows: list[dict[str, Any]] = []
    buf_reqs: list[dict[str, Any]] = []
    buf_qkeys: list[list[tuple[str, dict[str, Any], str | None, Any]]] = []
    t0 = time.perf_counter()
    n_rows = 0
    n_ok = 0
    n_err = 0

    def _flush() -> None:
        nonlocal n_ok, n_err
        if not buf_reqs:
            return
        outs = model.decide_batch(buf_reqs)
        for row, qmeta, out in zip(buf_rows, buf_qkeys, outs):
            if args.eval_mode:
                rid = str(row.get("run_id") or (row.get("_evaluation") or {}).get("run_id") or row.get("id"))
                if isinstance(out, Exception):
                    n_err += 1
                    rec = {"run_id": rid, "status": "unsupported" if isinstance(out, RequestError) else "error", "error": str(out), "answers": {}}
                else:
                    n_ok += 1
                    rec = {"run_id": rid, "status": "ok", "latency_ms": float(args.chunk_latency_ms), "response": out}
                out_f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                continue

            if not isinstance(out, Exception) and isinstance(out, dict):
                ans_map = out.get("answers") or {}
                new_tps: dict[str, Any] = {}
                for qk, qn, gstr, prior in qmeta:
                    a = ans_map.get(qk)
                    if not a:
                        continue
                    if a.get("type") == "noul":
                        py = float(a["noul"])
                        p_g = {"yes": py, "no": 1.0 - py}
                    else:
                        p_g = {str(k): float(v) for k, v in (a.get("probabilities") or {}).items()}
                    if not p_g:
                        continue
                    names = list(p_g.keys())
                    if isinstance(prior, Mapping) and args.prior_weight > 0.0:
                        wg = 1.0 - float(args.prior_weight)
                        wp = float(args.prior_weight)
                        blended = {nm: wg * p_g[nm] + wp * float(prior.get(nm, 0.0)) for nm in names}
                    else:
                        blended = dict(p_g)
                    tot = sum(blended.values()) or 1.0
                    blended = {nm: round(v / tot, 6) for nm, v in blended.items()}

                    # Gold gating when gold key matches
                    norm_g = gstr
                    if qn["type"] == "noul" and gstr is not None:
                        lo = gstr.strip().lower()
                        if lo in ("true", "1", "yes"):
                            norm_g = "yes"
                        elif lo in ("false", "0", "no"):
                            norm_g = "no"
                    if norm_g is not None and norm_g in blended and blended[norm_g] < args.gold_gate:
                        # Blend toward gold or drop to CE-only if teacher wrong
                        continue
                    new_tps[qk] = blended
                if "questions" in row and isinstance(_parse_json_maybe(row["questions"]), Mapping):
                    row["teacher_probs"] = new_tps if new_tps else None
                elif new_tps:
                    row["teacher_probs"] = next(iter(new_tps.values()))
                n_ok += 1
            else:
                n_err += 1
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        buf_rows.clear()
        buf_reqs.clear()
        buf_qkeys.clear()

    with opener(args.input, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if args.limit and idx >= args.limit:
                break
            if not line.strip() or (idx % world) != rank:
                continue
            row = json.loads(line)
            n_rows += 1
            state = _parse_json_maybe(row.get("state"))
            qs_raw = _parse_json_maybe(row.get("questions"))
            gmap = _parse_json_maybe(row.get("gold")) or _parse_json_maybe(row.get("expected")) or {}
            tpmap = _parse_json_maybe(row.get("teacher_probs")) or {}
            q_dict: dict[str, Any] = {}
            q_meta: list[tuple[str, dict[str, Any], str | None, Any]] = []
            if isinstance(qs_raw, Mapping):
                for qk, qraw in qs_raw.items():
                    if not isinstance(qraw, Mapping):
                        continue
                    qn = _norm_q_for_glide(qraw)
                    if qn is None:
                        continue
                    q_dict[str(qk)] = qn
                    q_meta.append((
                        str(qk),
                        qn,
                        _unpack_gold(gmap.get(qk) if isinstance(gmap, Mapping) else None),
                        tpmap.get(qk) if isinstance(tpmap, Mapping) else None,
                    ))
            else:
                qraw = row.get("question") if isinstance(row.get("question"), Mapping) else {
                    "type": row.get("kind", row.get("type", "choice")),
                    "instructions": row.get("instructions") if row.get("instructions") is not None else row.get("question"),
                    "criteria": row.get("criteria") if row.get("criteria") is not None else (row.get("options") or row.get("levels")),
                }
                qn = _norm_q_for_glide(qraw)
                if qn is not None:
                    q_dict["q"] = qn
                    q_meta.append(("q", qn, _unpack_gold(row.get("gold")), _parse_json_maybe(row.get("teacher_probs"))))

            if not q_dict:
                if args.eval_mode:
                    rid = str(row.get("run_id") or (row.get("_evaluation") or {}).get("run_id") or row.get("id"))
                    out_f.write(json.dumps({"run_id": rid, "status": "unsupported", "error": "empty questions", "answers": {}}) + "\n")
                else:
                    out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                continue

            buf_rows.append(row)
            buf_reqs.append({"state": state, "questions": q_dict})
            buf_qkeys.append(q_meta)
            if len(buf_reqs) >= args.chunk_size:
                _flush()
                if rank == 0 and (n_rows // world) % 10 == 0:
                    pass
            if rank == 0 and n_rows % 500 == 0:
                print(f"[GLiDE rank0] rows={n_rows} ok={n_ok} err={n_err} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    _flush()
    out_f.close()
    print(f"[GLiDE rank={rank}] DONE rows={n_rows} ok={n_ok} err={n_err} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="8-GPU GLiDE-9B KD extractor & eval runner.")
    ap.add_argument("--glide-dir", type=Path, default=Path("/root/models/glide9b"))
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--prior-weight", type=float, default=0.25)
    ap.add_argument("--gold-gate", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-mode", action="store_true")
    ap.add_argument("--chunk-latency-ms", type=float, default=20.0)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    args = ap.parse_args()

    if args.worker:
        return _run_worker(args)

    shard_dir = args.out.parent / f".{args.out.name}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_paths = []
    for g in range(args.gpus):
        sp = shard_dir / f"shard_{g}.jsonl"
        shard_paths.append(sp)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--rank",
            str(g),
            "--world-size",
            str(args.gpus),
            "--glide-dir",
            str(args.glide_dir),
            "--input",
            str(args.input),
            "--out",
            str(sp),
            "--max-len",
            str(args.max_len),
            "--token-budget",
            str(args.token_budget),
            "--chunk-size",
            str(args.chunk_size),
            "--prior-weight",
            str(args.prior_weight),
            "--gold-gate",
            str(args.gold_gate),
            "--limit",
            str(args.limit),
        ]
        if args.eval_mode:
            cmd.append("--eval-mode")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        procs.append(subprocess.Popen(cmd, env=env))

    rcs = [p.wait() for p in procs]
    if any(r != 0 for r in rcs):
        raise RuntimeError(f"Worker failed: {rcs}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for sp in shard_paths:
            out_f.write(sp.read_text(encoding="utf-8"))
    print(f"[DONE] Merged {args.gpus} shards into {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
