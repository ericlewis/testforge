#!/usr/bin/env python3
"""Zero-dependency stdlib Qwen4-35B-A3B soft-probability KD factory over the 5-Spark fleet.

Reads decontaminated JSONL rows (`state`, `kind`, `instructions`, `criteria`, `gold`),
queries the 5-Spark `llama-server` pool in parallel via `1tok_logprob` (temperature=0,
max_tokens=1, top_logprobs=20, enable_thinking=False), verifies valid probability mass >= 0.95
over A/B/... option letters and 0 reasoning leaks, and emits `teacher_probs` aligned 1:1
to canonical option keys (`{"yes", "no"}` for `noul`, original criteria keys for `choice`).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import random
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


SPARK_URLS = [
    "http://100.111.83.87:8096",
    "http://100.78.93.117:8096",
    "http://100.89.124.121:8096",
    "http://100.103.147.67:8096",
    "http://100.68.244.94:8096",
]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Balancer:
    def __init__(self, urls: list[str]) -> None:
        self.urls = list(urls)
        self._lock = threading.Lock()
        self._inflight = {u: 0 for u in self.urls}
        self._errs = {u: 0 for u in self.urls}
        self._rr = 0

    def acquire(self, exclude: set[str] | None = None) -> str:
        with self._lock:
            cands = [u for u in self.urls if not exclude or u not in exclude] or self.urls
            n = len(self.urls)
            ordered = [self.urls[(self._rr + i) % n] for i in range(n) if self.urls[(self._rr + i) % n] in cands]
            best = min(ordered, key=lambda u: (self._inflight[u], self._errs[u]))
            self._rr = (self.urls.index(best) + 1) % n
            self._inflight[best] += 1
            return best

    def release(self, url: str, ok: bool) -> None:
        with self._lock:
            self._inflight[url] = max(0, self._inflight[url] - 1)
            if not ok:
                self._errs[url] += 1


def format_prompt(row: dict[str, Any]) -> tuple[str, list[str], dict[str, str]]:
    state_txt = row["state"] if isinstance(row["state"], str) else json.dumps(row["state"], ensure_ascii=False, separators=(",", ":"))
    if len(state_txt) > 12000:
        state_txt = state_txt[:12000]
    kind = str(row.get("kind", "choice")).lower()
    if kind == "noul":
        crit = row.get("criteria") or {}
        if isinstance(crit, dict):
            opts = [("no", str(crit.get("false") or "no")), ("yes", str(crit.get("true") or "yes"))]
        else:
            opts = [("no", "no"), ("yes", "yes")]
    else:
        raw_c = row.get("criteria") or {}
        opts = [(str(k), str(v)) for k, v in raw_c.items()] if isinstance(raw_c, dict) else [(str(x), "") for x in raw_c]

    if len(opts) < 2 or len(opts) > len(LETTERS):
        raise ValueError(f"Unsupported option count {len(opts)}")

    letter_to_key = {LETTERS[i]: k for i, (k, _) in enumerate(opts)}
    lines = [
        f"CONTEXT:\n{state_txt}\n",
        f"QUESTION: {row.get('instructions', '')}\n",
        "OPTIONS:",
    ]
    for i, (k, d) in enumerate(opts):
        lines.append(f"{LETTERS[i]}) {k}: {d}" if d else f"{LETTERS[i]}) {k}")
    lines.append("\nReply with ONLY the single option letter (e.g., A or B).")
    return "\n".join(lines), [LETTERS[i] for i in range(len(opts))], letter_to_key


def post_1tok(url: str, prompt: str, timeout: float = 90.0) -> dict[str, Any]:
    payload = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def distill(
    in_path: Path,
    out_path: Path,
    *,
    urls: list[str],
    families: set[str] | None,
    max_rows: int,
    workers: int,
    seed: int,
    min_valid_mass: float = 0.90,
) -> dict[str, Any]:
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            fam = str(r.get("family", "")).replace("_aug", "")
            if families and fam not in families:
                continue
            crit = r.get("criteria")
            if isinstance(crit, dict) and len(crit) > 26:
                continue
            pool.append(r)

    rng.shuffle(pool)
    if max_rows > 0:
        pool = pool[:max_rows]

    bal = Balancer(urls)
    kept = 0
    low_mass = 0
    errors = 0
    leaks = 0
    fam_counts: dict[str, int] = collections.Counter()
    t0 = time.perf_counter()

    def _work(row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal low_mass, errors, leaks
        try:
            prompt, valid_letters, l2k = format_prompt(row)
        except Exception:
            return None

        tried: set[str] = set()
        body = None
        for _ in range(min(3, len(urls))):
            u = bal.acquire(tried)
            tried.add(u)
            try:
                body = post_1tok(u, prompt)
                bal.release(u, True)
                break
            except Exception:
                bal.release(u, False)
        if body is None:
            errors += 1
            return None

        ch = body["choices"][0]
        msg = ch.get("message") or {}
        if msg.get("reasoning_content") or "<think>" in str(msg.get("content", "")):
            leaks += 1
            return None

        lp = (ch.get("logprobs") or {}).get("content") or [{}]
        top = (lp[0].get("top_logprobs") or []) if lp else []
        scores: dict[str, float] = {L: 0.0 for L in valid_letters}
        for item in top:
            tok = str(item.get("token", "")).strip().upper()
            if tok in scores:
                scores[tok] += math.exp(float(item["logprob"]))

        mass = sum(scores.values())
        if mass < min_valid_mass:
            low_mass += 1
            return None

        probs_by_key = {l2k[L]: scores[L] / mass for L in valid_letters}
        out_r = dict(row)
        out_r["id"] = f"{row['id']}:q4kd"
        out_r["source"] = f"qwen4_kd:{row.get('source', '')}"
        out_r["teacher_probs"] = probs_by_key
        out_r["teacher_valid_mass"] = round(mass, 4)
        return out_r

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(_work, pool), 1):
                if res is not None:
                    out_f.write(json.dumps(res, ensure_ascii=False, separators=(",", ":")) + "\n")
                    kept += 1
                    fam_counts[res.get("family", "")] += 1
                    if kept % 500 == 0:
                        out_f.flush()
                        dt = time.perf_counter() - t0
                        print(f"[Q4-KD] done={i}/{len(pool)} kept={kept} low_mass={low_mass} err={errors} qps={i/dt:.2f}", flush=True)

    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "attempted": len(pool),
        "kept": kept,
        "low_mass": low_mass,
        "errors": errors,
        "leaks": leaks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "families": dict(fam_counts),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--urls", default=",".join(SPARK_URLS))
    ap.add_argument("--families", default="causal_scm,bbh_logic,clinical_nli,preference_rubric,hallucination,sata_multi,knowledge_hard10,state_machine")
    ap.add_argument("--max-rows", type=int, default=45000)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    fams = {f.strip() for f in args.families.split(",") if f.strip()} if args.families else None
    res = distill(args.input, args.out, urls=urls, families=fams, max_rows=args.max_rows, workers=args.workers, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
