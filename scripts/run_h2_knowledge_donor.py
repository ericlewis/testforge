#!/usr/bin/env python3
"""Train & evaluate the v1.1.5 H2 Knowledge/Code/Causal Donor from Herb-150M v1.1.4.

Follows the exact disjoint holdout protocol agreed with vp-research (#53):
  - For each of `v38_pyexec_32k_karpo_kd`, `v39_arts_math_60k_karpo_kd`,
    `v41_causal_clinical_sarcasm_musr_60k_karpo_kd`, and
    `v45_real_causal_halluc_math_irony_pref_60k_karpo_kd` in `~/bucket/stage3_ready/`:
    shuffle indices with `random.Random(9115)` and HOLD OUT the first 300 shuffled
    rows for strictly disjoint evaluation (`1,200` held-out probe rows total).
  - Train H2 donor via `testforge.training.lwf_lab.train_lwf_arm` with
    `freeze_below_layer=4`, `anchor_kl_on_all=False` (replay-only LwF),
    and Karpo-KD replay from `replay_combined_40000.parquet`.
  - Evaluate `v1.1.4` baseline vs raw H2 donor vs WiSE-FT merges (`0.25, 0.40, 0.60`)
    on the disjoint 1,200-row knowledge/code/causal probe, `v11_val_balanced`,
    `nli_144_confirmation`, and `ex418`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TARGET_FILES = (
    ("v38_pyexec", "v38_pyexec_32k_karpo_kd.parquet"),
    ("v39_arts_math", "v39_arts_math_60k_karpo_kd.parquet"),
    ("v41_causal", "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet"),
    ("v45_real_causal_math", "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet"),
)


def split_disjoint_rows(
    rows: Sequence[dict[str, Any]],
    *,
    seed: int = 9115,
    holdout_n: int = 300,
    max_train: int = 4000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shuffles indices with `random.Random(seed)` and returns `(holdout[:holdout_n], train[:max_train])`."""
    idxs = list(range(len(rows)))
    random.Random(seed).shuffle(idxs)
    holdout = [rows[i] for i in idxs[:holdout_n]]
    train_idxs = idxs[holdout_n:]
    if max_train > 0 and len(train_idxs) > max_train:
        train_idxs = train_idxs[:max_train]
    train = [rows[i] for i in train_idxs]
    return holdout, train


def build_wise_ft_merge(
    base_dir: Path,
    donor_dir: Path,
    out_dir: Path,
    alpha: float,
) -> Path:
    """FP64 linear task-vector merge: `(1 - alpha) * base + alpha * donor` across model & head."""
    from safetensors.torch import load_file, save_file
    import torch

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(base_dir.iterdir()):
        if p.is_file() and p.name not in ("model.safetensors", "joint_head.safetensors", "SHA256SUMS"):
            shutil.copy2(p, out_dir / p.name)

    for fname in ("model.safetensors", "joint_head.safetensors"):
        b_sd = load_file(str(base_dir / fname), device="cpu")
        d_sd = load_file(str(donor_dir / fname), device="cpu")
        merged: dict[str, torch.Tensor] = {}
        for k, bv in b_sd.items():
            dv = d_sd.get(k)
            if dv is not None and bv.is_floating_point() and bv.shape == dv.shape:
                m = (1.0 - alpha) * bv.to(torch.float64) + alpha * dv.to(torch.float64)
                merged[k] = m.to(dtype=bv.dtype).contiguous()
            else:
                merged[k] = bv.contiguous()
        save_file(merged, str(out_dir / fname))
    return out_dir


def _extract_questions_for_eval(rows: Sequence[Mapping[str, Any]], *, max_q: int = 0) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in rows:
        state = row.get("state")
        qs = json.loads(row["questions"]) if isinstance(row.get("questions"), str) else row.get("questions")
        gs = json.loads(row["gold"]) if isinstance(row.get("gold"), str) else row.get("gold")
        if not isinstance(qs, Mapping) or not isinstance(gs, Mapping):
            continue
        for qid, raw_q in qs.items():
            if not isinstance(raw_q, Mapping):
                continue
            kind = str(raw_q.get("type") or raw_q.get("kind") or "").lower()
            if kind not in ("choice", "score", "noul"):
                continue
            instr = raw_q.get("instructions") or raw_q.get("prompt") or qid
            q_text = json.dumps(instr, sort_keys=True) if isinstance(instr, Mapping) else str(instr)
            crit = raw_q.get("criteria")
            if isinstance(crit, Mapping):
                opts = {str(k): str(v or "") for k, v in crit.items()}
                keys = list(opts.keys())
            elif isinstance(crit, Sequence) and not isinstance(crit, (str, bytes)):
                opts = {str(i): str(v or "") for i, v in enumerate(crit)}
                keys = list(opts.keys())
            else:
                continue
            raw_g = gs.get(qid)
            if not isinstance(raw_g, Mapping):
                continue
            pm = raw_g.get("probabilities")
            if kind == "noul":
                low_c = {k.strip().lower(): v for k, v in opts.items()}
                if "true" not in opts and "yes" in low_c:
                    opts["true"] = low_c["yes"]
                if "false" not in opts and "no" in low_c:
                    opts["false"] = low_c["no"]
                pt = None
                if isinstance(pm, Mapping):
                    low = {str(k).lower(): float(v) for k, v in pm.items()}
                    pt = low.get("true", low.get("yes", low.get("1")))
                    if pt is None:
                        pf = low.get("false", low.get("no", low.get("0")))
                        pt = 1.0 - pf if pf is not None else None
                elif raw_g.get("noul") is not None:
                    pt = float(raw_g["noul"])
                elif raw_g.get("label") is not None:
                    lbl = str(raw_g["label"]).strip().lower()
                    pt = 1.0 if lbl in ("true", "yes", "1") else (0.0 if lbl in ("false", "no", "0") else None)
                if pt is None:
                    continue
                target = [float(pt), float(1.0 - pt)]
            else:
                target = None
                if isinstance(pm, Mapping):
                    vec = [float(pm.get(k, 0.0)) for k in keys]
                    tot = sum(vec)
                    if tot > 1e-9:
                        target = [v / tot for v in vec]
                if target is None:
                    lbl = raw_g.get("choice", raw_g.get("score", raw_g.get("label")))
                    if lbl is not None and str(lbl) in keys:
                        target = [1.0 if k == str(lbl) else 0.0 for k in keys]
                if target is None:
                    continue
            items.append(
                {
                    "state": state,
                    "question": q_text,
                    "kind": kind,
                    "options": opts,
                    "keys": keys,
                    "target": target,
                }
            )
            if max_q > 0 and len(items) >= max_q:
                return items
    return items


def eval_checkpoint_suite(
    ckpt_dir: Path,
    probe_sets: Mapping[str, Sequence[dict[str, Any]]],
    *,
    batch_size: int = 24,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForMultipleChoice

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForMultipleChoice.from_pretrained(
        str(ckpt_dir), trust_remote_code=True, attn_implementation="sdpa"
    ).to(dev).eval()

    # ex418 canary
    st = {"invoice": {"id": "inv-1", "status": "paid", "method": "ach"}}
    ex418 = {
        "unpaid_p_true": round(float(model.verify(st, "Is the invoice unpaid?")["probabilities"]["true"]), 6),
        "paid_p_true": round(float(model.verify(st, "Is the invoice paid?")["probabilities"]["true"]), 6),
        "not_paid_p_true": round(float(model.verify(st, "The invoice has not been paid.")["probabilities"]["true"]), 6),
        "method_ach": round(
            float(model.choose(st, "How was it paid?", {"ach": "ACH bank transfer", "card": "Credit card"})["probabilities"]["ach"]),
            6,
        ),
    }

    res: dict[str, Any] = {"ex418": ex418, "splits": {}}
    for sp_name, items in probe_sets.items():
        if not items:
            continue
        correct = 0
        nlls: list[float] = []
        briers: list[float] = []
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            reqs = []
            for it in chunk:
                req = {
                    "state": it["state"],
                    "question": it["question"],
                    "kind": it["kind"],
                    "options": it["options"] if it["kind"] != "score" else None,
                    "levels": it["options"] if it["kind"] == "score" else None,
                }
                reqs.append(req)
            outs = model.decide_batch(reqs, orders=1, batch_size=batch_size, max_seq_len=2048, on_overflow="truncate", warn_on_truncate=False)
            for it, out in zip(chunk, outs):
                pm = out["probabilities"]
                if it["kind"] == "noul":
                    p = [float(pm["true"]), float(pm["false"])]
                else:
                    p = [float(pm[k]) for k in it["keys"]]
                y = it["target"]
                if int(np.argmax(p)) == int(np.argmax(y)):
                    correct += 1
                nlls.append(float(-sum(yi * math.log(max(pi, 1e-12)) for yi, pi in zip(y, p))))
                briers.append(float(sum((pi - yi) ** 2 for yi, pi in zip(y, p))))
        res["splits"][sp_name] = {
            "n": len(items),
            "acc": round(correct / len(items), 5),
            "nll": round(float(np.mean(nlls)), 5),
            "brier": round(float(np.mean(briers)), 5),
        }

    # Macro-average across the held-out H2 knowledge splits (exclude non-regression splits)
    h2_keys = [k for k in res["splits"] if k not in ("v11_val_balanced", "nli_144_confirmation")]
    if h2_keys:
        res["h2_probe_macro_acc"] = round(sum(res["splits"][k]["acc"] for k in h2_keys) / len(h2_keys), 5)
        res["h2_probe_macro_nll"] = round(sum(res["splits"][k]["nll"] for k in h2_keys) / len(h2_keys), 5)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    import pyarrow.parquet as pq
    from testforge.training.lwf_lab import LwFTrainConfig, train_lwf_arm

    ap = argparse.ArgumentParser(description="Train & evaluate v1.1.5 H2 Knowledge/Code/Causal donor from v1.1.4.")
    ap.add_argument("--bucket-dir", type=Path, default=Path.home() / "bucket")
    ap.add_argument("--base-dir", type=Path, default=Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "bucket/research/v115_h2_know_donor")
    ap.add_argument("--seed", type=int, default=9115)
    ap.add_argument("--holdout-per-file", type=int, default=300)
    ap.add_argument("--train-per-file", type=int, default=4000)
    ap.add_argument("--replay-rows", type=int, default=8000)
    ap.add_argument("--freeze-below-layer", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--encoder-lr", type=float, default=1.2e-5)
    ap.add_argument("--head-lr", type=float, default=4.0e-5)
    ap.add_argument("--beta-lwf", type=float, default=0.40)
    ap.add_argument(
        "--target-files",
        nargs="+",
        default=[f"{tag}={fname}" for tag, fname in TARGET_FILES],
        help="List of tag=filename entries under stage3_ready/.",
    )
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s3_dir = args.bucket_dir / "stage3_ready"

    parsed_targets = []
    for spec in args.target_files:
        tag, fname = spec.split("=", 1)
        parsed_targets.append((tag.strip(), fname.strip()))

    target_train_rows: list[dict[str, Any]] = []
    probe_sets: dict[str, list[dict[str, Any]]] = {}
    for tag, fname in parsed_targets:
        p = s3_dir / fname
        rows = pq.read_table(p).to_pylist()
        holdout, tr = split_disjoint_rows(
            rows, seed=args.seed, holdout_n=args.holdout_per_file, max_train=args.train_per_file
        )
        probe_sets[tag] = _extract_questions_for_eval(holdout)
        target_train_rows.extend(tr)
        print(f"[data] {tag}: total={len(rows)} holdout_q={len(probe_sets[tag])} train_rows={len(tr)}", flush=True)

    # Non-regression eval splits
    eval_cal = args.bucket_dir / "eval_cal"
    probe_sets["v11_val_balanced"] = _extract_questions_for_eval(
        pq.read_table(eval_cal / "v11_val_balanced.parquet").to_pylist(), max_q=600
    )
    probe_sets["nli_144_confirmation"] = _extract_questions_for_eval(
        pq.read_table(eval_cal / "nli_144_confirmation.parquet").to_pylist()
    )

    # Replay rows for anchor LwF
    rep_path = args.bucket_dir / "ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_combined_40000.parquet"
    rep_all = pq.read_table(rep_path).to_pylist()
    rep_idxs = list(range(len(rep_all)))
    random.Random(args.seed).shuffle(rep_idxs)
    replay_rows = [rep_all[i] for i in rep_idxs[: args.replay_rows]]
    print(f"[data] Replay rows={len(replay_rows)} | Target train rows={len(target_train_rows)}", flush=True)

    # 1. Baseline v1.1.4 eval
    print("[eval] Evaluating v1.1.4 baseline...", flush=True)
    base_eval = eval_checkpoint_suite(args.base_dir, probe_sets)
    print(
        f"[baseline v1.1.4] h2_macro_acc={base_eval.get('h2_probe_macro_acc')} "
        f"v11_val={base_eval['splits']['v11_val_balanced']['acc']} "
        f"nli144={base_eval['splits']['nli_144_confirmation']['acc']} "
        f"ex418_unpaid={base_eval['ex418']['unpaid_p_true']}",
        flush=True,
    )

    # 2. Train H2 Knowledge/Code/Causal Donor
    donor_dir = args.out_dir / f"donor_f{args.freeze_below_layer}_s{args.max_steps}"
    cfg = LwFTrainConfig(
        max_steps=args.max_steps,
        batch_size=16,
        grad_accum=2,
        max_seq_len=2048,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        llrd=0.85,
        slice_upsample_ratio=0.65,
        distill_mode="temp_kl",
        alpha_kd=0.80,
        tau=1.6,
        beta_lwf=args.beta_lwf,
        tau_lwf=2.0,
        replay_kd_weight=0.50,
        freeze_below_layer=args.freeze_below_layer,
        ema_mode="edm2",
        max_tokens_per_batch=16384,
        gradient_checkpointing=True,
        anchor_kl_on_all=False,
        seed=args.seed,
    )
    print(f"[train] Launching H2 donor training -> {donor_dir}...", flush=True)
    train_meta = train_lwf_arm(
        args.base_dir,
        target_train_rows,
        replay_rows,
        cfg,
        donor_dir,
        device_spec="cuda",
        attn_implementation="sdpa",
    )
    print(f"[train] Done in {train_meta['elapsed_s']}s: {train_meta}", flush=True)

    # Copy bundle companion files needed by AutoModelForMultipleChoice
    for fn in ("modeling_herb.py", "modeling_ultrabert.py", "configuration_ultrabert.py", "hybrid_sab_head.py", "cosine_head.py", "encoder_decision.py", "lean_sequence.py", "decision.json", "decision_template.jinja", "unsloth_decision_config.json", "LICENSE"):
        sp = args.base_dir / fn
        dp = donor_dir / fn
        if sp.is_file() and not dp.is_file():
            shutil.copy2(sp, dp)

    # 3. Evaluate raw donor + WiSE-FT merges (0.25, 0.40, 0.60)
    results: dict[str, Any] = {
        "seed": args.seed,
        "holdout_per_file": args.holdout_per_file,
        "train_config": cfg.to_dict(),
        "train_meta": train_meta,
        "baseline_v114": base_eval,
        "candidates": {},
    }

    donor_eval = eval_checkpoint_suite(donor_dir, probe_sets)
    results["candidates"]["donor_raw_1.00"] = donor_eval
    print(
        f"[donor_raw] h2_macro_acc={donor_eval.get('h2_probe_macro_acc')} "
        f"(delta={donor_eval.get('h2_probe_macro_acc', 0) - base_eval.get('h2_probe_macro_acc', 0):+.5f}) "
        f"v11_val={donor_eval['splits']['v11_val_balanced']['acc']} "
        f"nli144={donor_eval['splits']['nli_144_confirmation']['acc']} "
        f"ex418_unpaid={donor_eval['ex418']['unpaid_p_true']}",
        flush=True,
    )

    best_alpha = None
    best_score = -1e9
    for alpha in (0.25, 0.40, 0.60):
        m_dir = args.out_dir / f"wise_ft_a{int(round(alpha * 100)):02d}"
        build_wise_ft_merge(args.base_dir, donor_dir, m_dir, alpha=alpha)
        m_eval = eval_checkpoint_suite(m_dir, probe_sets)
        key = f"wise_ft_{alpha:.2f}"
        results["candidates"][key] = m_eval
        delta_h2 = m_eval.get("h2_probe_macro_acc", 0.0) - base_eval.get("h2_probe_macro_acc", 0.0)
        delta_val = m_eval["splits"]["v11_val_balanced"]["acc"] - base_eval["splits"]["v11_val_balanced"]["acc"]
        print(
            f"[{key}] h2_macro_acc={m_eval.get('h2_probe_macro_acc')} ({delta_h2:+.5f}) "
            f"v11_val={m_eval['splits']['v11_val_balanced']['acc']} ({delta_val:+.5f}) "
            f"nli144={m_eval['splits']['nli_144_confirmation']['acc']} "
            f"ex418_unpaid={m_eval['ex418']['unpaid_p_true']}",
            flush=True,
        )
        if delta_val >= -0.005 and m_eval["ex418"]["unpaid_p_true"] <= 0.25 and delta_h2 > best_score:
            best_score = delta_h2
            best_alpha = key

    results["best_non_regressing_candidate"] = best_alpha
    results["total_elapsed_s"] = round(time.time() - t0, 2)
    rep_path = args.out_dir / "h2_donor_report.json"
    rep_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Wrote {rep_path}", flush=True)


if __name__ == "__main__":
    main()
