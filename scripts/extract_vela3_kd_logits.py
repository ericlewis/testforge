#!/usr/bin/env python
"""Extract Apache-2.0 vela3-fast decisions-only KD teacher probs (o1+o2 averaged logits) into LwF parquet."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

LEAK_RE = re.compile(r"(dev|val|test|hold|sealed|eval)", re.I)
_TOK = re.compile(r"[^a-z0-9]+")
_LEAK_TOKENS = {"dev", "val", "test", "hold", "sealed", "eval", "valid", "validation", "holdout"}
# Empirical #227 bubbles head-to-head guardrail: vela3-fast scores 39%/37%/60%/57% on these
# (far below v1.1.4 & H2a), whereas it beats v1.1.4 on v45_real (+8pp) & repair_triage (92.5%).
VELA3_WEAK_SLICE_PATTERNS = ("v38_pyexec", "v39_arts_math", "v41_causal", "v41_cladder", "invoice_matching")
MODES = ("vela_only", "ensemble_50_50", "gold_gated_ensemble")


def softmax(z, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / float(T)
    e = np.exp(z - z.max())
    return e / e.sum()


def average_order_logits(z_o1, z_o2_reversed_order) -> np.ndarray:
    """0.5*(z_o1 + unperm(z_o2)); o2 was scored with options in reversed order [K-1..0]."""
    a = np.asarray(z_o1, dtype=np.float64)
    b = np.asarray(z_o2_reversed_order, dtype=np.float64)[::-1]
    if a.shape != b.shape:
        raise ValueError("o1/o2 logit shapes differ")
    return 0.5 * (a + b)


def _entropy(p) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(-(p * np.log(np.clip(p, 1e-12, None))).sum())


def _smoothed_gold(k: int, gold_idx: int, eps: float = 0.05) -> np.ndarray:
    p = np.full(k, eps / max(k - 1, 1))
    p[gold_idx] = 1.0 - eps if k > 1 else 1.0
    return p / p.sum()


def blend_teacher_distributions(karpo_probs, vela_probs, gold_idx, mode="gold_gated_ensemble", min_gold_prob=0.5):
    """Return (probs, teacher_source)."""
    v = np.asarray(vela_probs, dtype=np.float64)
    k = None if karpo_probs is None else np.asarray(karpo_probs, dtype=np.float64)
    if mode == "vela_only" or (mode == "ensemble_50_50" and k is None):
        return v / v.sum(), "vela"
    if mode == "ensemble_50_50":
        p = 0.5 * k + 0.5 * v
        return p / p.sum(), "ensemble"
    if mode != "gold_gated_ensemble":
        raise ValueError(f"unknown mode {mode}")
    ok = gold_idx is not None and gold_idx >= 0 and (
        int(np.argmax(v)) == gold_idx or v[gold_idx] >= min_gold_prob)
    if ok:
        if k is None:
            return v / v.sum(), "vela_gold_agree"
        p = 0.5 * k + 0.5 * v
        return p / p.sum(), "ensemble_gold_agree"
    if k is not None:
        return k / k.sum(), "karpo_fallback"
    if gold_idx is not None and gold_idx >= 0:
        return _smoothed_gold(len(v), gold_idx), "gold_fallback"
    return v / v.sum(), "vela_ungated"


def assert_no_eval_split_leakage(path=None, rows=None, allow_eval_probe=False):
    if allow_eval_probe:
        return
    if path is not None:
        for part in Path(path).parts[-2:]:
            if any(t in _LEAK_TOKENS or t.startswith(("hold", "eval", "sealed")) for t in _TOK.split(part.lower())):
                raise ValueError(f"eval-split leakage guard: path {path} matches {LEAK_RE.pattern}")
    for r in rows or []:
        s = str(r.get("split", "") or "")
        if s and LEAK_RE.search(s):
            raise ValueError(f"eval-split leakage guard: row split={s!r}")


class MockTeacher:
    """Deterministic CPU teacher with option-position bias (for --dry-run)."""
    def logits(self, state, question, options, order):
        h = abs(hash((state, question))) % 997
        rng = np.random.default_rng(h)
        base = rng.normal(size=len(options))
        z = np.array([base[i] for i in order]) + 0.1 * np.arange(len(order))
        return z


class Vela3Teacher:
    """Decisions-only loader: model.safetensors backbone + cosine/MLP head; raw pre-softmax logits."""
    def __init__(self, path, dtype="bf16", device=None):
        import torch
        try:
            torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])
        except Exception:
            pass
        sys.path.insert(0, str(path))
        from vela3_encoder import DecisionEncoder
        self.torch = torch
        self.m = DecisionEncoder.load(path, device=device)
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        if dtype == "bf16":
            self.m.encoder.to(self.dtype)

    def logits(self, state, question, options, order):
        torch = self.torch
        q = {"type": "choice", "instructions": question, "criteria": {options[i]: "" for i in order}}
        rec = self.m.encode(state, q)
        x = torch.tensor([rec["ids"]], device=self.m.device)
        with torch.no_grad():
            H = self.m.encoder(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
            return self.m._logits(H, [rec])[0].double().cpu().numpy()


def score_row(teacher, row, T_vela):
    opts = list(row["options"]); k = len(opts)
    fwd, rev = list(range(k)), list(range(k - 1, -1, -1))
    z1 = teacher.logits(row["state"], row["question"], opts, fwd)
    z2 = teacher.logits(row["state"], row["question"], opts, rev)
    z = average_order_logits(z1, z2)
    return z, softmax(z, T_vela)


def read_rows(path):
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _maybe_json(val):
    if isinstance(val, str):
        s = val.strip()
        if s and s[0] in "{[":
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def normalize_input_rows(rows):
    """Expand nested stage3_ready/entity_other_v1 (`questions`/`gold`) rows into flat rows."""
    flat = []
    for r in rows:
        if "options" in r and r.get("options"):
            st = r["state"]
            if not isinstance(st, str):
                st = json.dumps(st, ensure_ascii=False, sort_keys=True)
            item = dict(r)
            item["state"] = st
            flat.append(item)
            continue
        q_dict = _maybe_json(r.get("questions"))
        if not isinstance(q_dict, dict):
            continue
        g_dict = _maybe_json(r.get("gold")) or {}
        tp_dict = _maybe_json(r.get("teacher_probs")) or {}
        st = r.get("state", "")
        if not isinstance(st, str):
            st = json.dumps(st, ensure_ascii=False, sort_keys=True)
        src_slice = str(r.get("source_slice") or r.get("source_family") or r.get("workflow") or r.get("source") or "")
        for qid, qspec in q_dict.items():
            if not isinstance(qspec, dict):
                continue
            kind = str(qspec.get("type") or qspec.get("kind") or "choice").lower()
            instr = str(qspec.get("instructions") or qspec.get("prompt") or qid)
            crit = qspec.get("criteria")
            if isinstance(crit, dict) and crit:
                opt_keys = list(crit.keys())
                opts = [f"{k}: {crit[k]}" if crit[k] else str(k) for k in opt_keys]
            elif isinstance(crit, list) and crit:
                opt_keys = [str(i) for i in range(len(crit))]
                opts = [str(x) for x in crit]
            else:
                continue
            # Resolve gold_idx & karpo_probs aligned to opt_keys
            gold_idx = -1
            kp = None
            raw_g = g_dict.get(qid) if isinstance(g_dict, dict) else None
            if isinstance(raw_g, dict):
                gp = raw_g.get("probabilities")
                if isinstance(gp, dict):
                    arr = [float(gp.get(k, 0.0)) for k in opt_keys]
                    if sum(arr) > 0:
                        gold_idx = int(np.argmax(arr))
                        kp = arr
                elif isinstance(gp, list) and len(gp) == len(opt_keys):
                    arr = [float(x) for x in gp]
                    if sum(arr) > 0:
                        gold_idx = int(np.argmax(arr))
                        kp = arr
                elif "choice" in raw_g and str(raw_g["choice"]) in opt_keys:
                    gold_idx = opt_keys.index(str(raw_g["choice"]))
            raw_tp = tp_dict.get(qid) if isinstance(tp_dict, dict) else None
            if isinstance(raw_tp, dict):
                arr = [float(raw_tp.get(k, 0.0)) for k in opt_keys]
                if sum(arr) > 0:
                    kp = arr
            elif isinstance(raw_tp, list) and len(raw_tp) == len(opt_keys):
                arr = [float(x) for x in raw_tp]
                if sum(arr) > 0:
                    kp = arr
            flat.append({
                "state": st,
                "question": instr,
                "options": opts,
                "kind": kind,
                "gold_idx": gold_idx,
                "karpo_probs": kp,
                "source_slice": src_slice,
            })
    return flat


def extract(rows, teacher, T_vela=1.0, mode="gold_gated_ensemble", min_gold_prob=0.5):
    out = []
    for r in normalize_input_rows(rows):
        z, vp = score_row(teacher, r, T_vela)
        gold = r.get("gold_idx"); gold = -1 if gold is None else int(gold)
        kp = r.get("karpo_probs") or r.get("teacher_probs")
        tp, src = blend_teacher_distributions(kp, vp, gold, mode, min_gold_prob)
        out.append({
            "state": r["state"], "question": r["question"], "options": list(r["options"]),
            "kind": r.get("kind", "choice"), "teacher_probs": [float(x) for x in tp],
            "gold_idx": gold, "source_slice": r.get("source_slice", ""),
            "vela_correct": bool(gold >= 0 and int(np.argmax(vp)) == gold),
            "vela_gold_prob": float(vp[gold]) if gold >= 0 else float("nan"),
            "vela_entropy": _entropy(vp), "teacher_source": src,
        })
    return out


def write_parquet(recs, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs), path)


def assert_no_weak_vela3_slices(path=None, rows=None, allow_weak_slices=False):
    """Block distilling vela3-fast onto slices where it trails Herb-150M v1.1.4 (#227 bubbles audit)."""
    if allow_weak_slices:
        return
    if path is not None:
        low = Path(path).name.lower()
        for pat in VELA3_WEAK_SLICE_PATTERNS:
            if pat in low:
                raise ValueError(f"vela3 weak-slice guard (#227): {path} matches {pat!r} (pass --allow-weak-slices to override)")
    for r in rows or []:
        s = str(r.get("source_slice", "") or r.get("workflow", "") or "").lower()
        for pat in VELA3_WEAK_SLICE_PATTERNS:
            if pat in s:
                raise ValueError(f"vela3 weak-slice guard (#227): row slice {s!r} matches {pat!r}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-path", default="vllm-sr/vela3-fast")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--t-vela", type=float, default=1.0)
    ap.add_argument("--mode", choices=MODES, default="gold_gated_ensemble")
    ap.add_argument("--min-gold-prob", type=float, default=0.5)
    ap.add_argument("--allow-eval-probe", action="store_true")
    ap.add_argument("--allow-weak-slices", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for f in a.inputs:
        assert_no_eval_split_leakage(path=f, allow_eval_probe=a.allow_eval_probe)
        assert_no_weak_vela3_slices(path=f, allow_weak_slices=a.allow_weak_slices)
        rs = read_rows(f)
        assert_no_eval_split_leakage(rows=rs, allow_eval_probe=a.allow_eval_probe)
        assert_no_weak_vela3_slices(rows=rs, allow_weak_slices=a.allow_weak_slices)
        rows += rs
    teacher = MockTeacher() if a.dry_run else Vela3Teacher(a.model_path, a.dtype)
    recs = extract(rows, teacher, a.t_vela, a.mode, a.min_gold_prob)
    write_parquet(recs, a.output)
    print(f"wrote {len(recs)} rows -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
