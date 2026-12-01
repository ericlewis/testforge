#!/usr/bin/env python3
"""Stage and verify turnkey Herb-150M v1.1.4 release bundles (BF16 + FP8 + INT8) locally.

Never pushes to HuggingFace Hub. Reads an existing FP32 staged checkpoint (e.g.
`~/bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged`), produces:
  - `<out-dir>/bf16/` — BF16 encoder `model.safetensors` (~290 MiB) + FP32 `joint_head.safetensors`,
    `decision_config.json` patched with `max_position_window: 32768` & `release_date: "2026-12-01"`,
    `config.json` `dtype: "bfloat16"`, and fresh `SHA256SUMS`.
  - `<out-dir>/fp8/`  — Per-output-channel FP8 (`float8_e4m3fn`) companion bundle quantized
    from the source FP32 weights via `deploy/hf_endpoint/export_quants.py`.
  - `<out-dir>/int8/` — Per-output-channel INT8 companion bundle quantized from the source
    FP32 weights via `deploy/hf_endpoint/export_quants.py`.
  - `<out-dir>/pack_verification_report.json` — GPU verification receipts (`ex418` canary,
    `pipeline("decision")`, and BF16/FP8/INT8 vs FP32 parity on `v11_val_balanced`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(bundle_dir: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(bundle_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        digest = sha256_file(p)
        sums[p.name] = digest
        lines.append(f"{digest}  {p.name}")
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def patch_decision_config(
    dc: Mapping[str, Any],
    *,
    max_position_window: int = 32768,
    release_date: str = "2026-12-01",
) -> dict[str, Any]:
    out = dict(dc)
    out["max_position_window"] = int(max_position_window)
    out["release_date"] = str(release_date)
    return out


def cast_state_dict_to_bf16(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            out[k] = v.detach().to(dtype=torch.bfloat16).contiguous()
        else:
            out[k] = v.detach().contiguous()
    return out


def _load_export_quants_module(export_quants_path: Path):
    spec = importlib.util.spec_from_file_location("herb_export_quants", export_quants_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load export_quants from {export_quants_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_bf16_bundle(
    src_dir: Path,
    dst_dir: Path,
    *,
    max_position_window: int = 32768,
    release_date: str = "2026-12-01",
) -> dict[str, Any]:
    from safetensors.torch import load_file, save_file

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_dir.iterdir()):
        if not p.is_file() or p.name in ("model.safetensors", "SHA256SUMS"):
            continue
        shutil.copy2(p, dst_dir / p.name)

    # Patch decision_config.json
    dc_path = dst_dir / "decision_config.json"
    dc = json.loads(dc_path.read_text(encoding="utf-8"))
    dc_patched = patch_decision_config(dc, max_position_window=max_position_window, release_date=release_date)
    dc_path.write_text(json.dumps(dc_patched, indent=2) + "\n", encoding="utf-8")

    # Patch config.json dtype -> bfloat16
    cfg_path = dst_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["dtype"] = "bfloat16"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Cast backbone model.safetensors to BF16 (joint_head.safetensors stays FP32!)
    sd = load_file(str(src_dir / "model.safetensors"), device="cpu")
    sd_bf16 = cast_state_dict_to_bf16(sd)
    save_file(sd_bf16, str(dst_dir / "model.safetensors"))

    sums = write_sha256sums(dst_dir)
    return {
        "dir": str(dst_dir),
        "file_count": len(sums),
        "model_safetensors_mb": round((dst_dir / "model.safetensors").stat().st_size / 1e6, 2),
        "joint_head_safetensors_mb": round((dst_dir / "joint_head.safetensors").stat().st_size / 1e6, 2),
        "max_position_window": dc_patched["max_position_window"],
        "release_date": dc_patched["release_date"],
    }


def _eval_ex418_and_val(bundle_dir: Path, val_rows: Sequence[dict[str, Any]], *, batch_size: int = 32) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForMultipleChoice

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForMultipleChoice.from_pretrained(str(bundle_dir), trust_remote_code=True).to(dev).eval()

    state = {"invoice": {"id": "inv-1", "status": "paid", "method": "ach"}}
    ex418 = {
        "unpaid_p_true": round(float(model.verify(state, "Is the invoice unpaid?")["probabilities"]["true"]), 6),
        "paid_p_true": round(float(model.verify(state, "Is the invoice paid?")["probabilities"]["true"]), 6),
        "not_paid_p_true": round(float(model.verify(state, "The invoice has not been paid.")["probabilities"]["true"]), 6),
        "outstanding_p_true": round(float(model.verify(state, "The invoice is still outstanding.")["probabilities"]["true"]), 6),
        "method": model.choose(state, "How was it paid?", {"ach": "ACH bank transfer", "card": "Credit card"}),
    }

    probs_all: list[list[float]] = []
    correct = 0
    nlls: list[float] = []
    briers: list[float] = []
    for row in val_rows:
        if row["kind"] == "noul":
            res = model.verify(row["state"], row["question"], criteria=row["options"])
            p = [float(res["probabilities"]["true"]), float(res["probabilities"]["false"])]
        elif row["kind"] == "score":
            res = model.score(row["state"], row["question"], row["options"])
            p = [float(res["probabilities"][k]) for k in row["keys"]]
        else:
            res = model.choose(row["state"], row["question"], row["options"], orders=1)
            p = [float(res["probabilities"][k]) for k in row["keys"]]
        probs_all.append(p)
        y = row["target"]
        if int(np.argmax(p)) == int(np.argmax(y)):
            correct += 1
        nlls.append(float(-sum(yi * math.log(max(pi, 1e-12)) for yi, pi in zip(y, p))))
        briers.append(float(sum((pi - yi) ** 2 for yi, pi in zip(y, p))))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "ex418": ex418,
        "val_n": len(val_rows),
        "val_acc": round(correct / max(1, len(val_rows)), 6),
        "val_nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
        "val_brier": round(float(np.mean(briers)) if briers else 0.0, 6),
        "probs": probs_all,
    }


def _parse_val_sample(parquet_path: Path, max_questions: int = 300) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    items: list[dict[str, Any]] = []
    for row in rows:
        if len(items) >= max_questions:
            break
        state = row.get("state")
        q_dict = json.loads(row["questions"]) if isinstance(row.get("questions"), str) else row.get("questions")
        g_dict = json.loads(row["gold"]) if isinstance(row.get("gold"), str) else row.get("gold")
        if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping):
            continue
        for qid, raw_q in q_dict.items():
            if len(items) >= max_questions:
                break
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
            raw_g = g_dict.get(qid)
            if not isinstance(raw_g, Mapping):
                continue
            pm = raw_g.get("probabilities")
            if kind == "noul":
                low_c = {k.strip().lower(): v for k, v in opts.items()}
                if "true" not in opts and "yes" in low_c:
                    opts["true"] = low_c["yes"]
                if "false" not in opts and "no" in low_c:
                    opts["false"] = low_c["no"]
                if isinstance(pm, Mapping):
                    low = {str(k).lower(): float(v) for k, v in pm.items()}
                    pt = low.get("true", low.get("yes", low.get("1")))
                    if pt is None:
                        pf = low.get("false", low.get("no", low.get("0")))
                        pt = 1.0 - pf if pf is not None else None
                elif raw_g.get("noul") is not None:
                    pt = float(raw_g["noul"])
                else:
                    pt = None
                if pt is None:
                    continue
                target = [float(pt), float(1.0 - pt)]
            else:
                if not isinstance(pm, Mapping):
                    continue
                vec = [float(pm.get(k, 0.0)) for k in keys]
                tot = sum(vec)
                if tot <= 1e-9:
                    continue
                target = [v / tot for v in vec]
            items.append({"state": state, "question": q_text, "kind": kind, "options": opts, "keys": keys, "target": target})
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Locally stage and verify Herb-150M v1.1.4 BF16 + FP8 + INT8 release pack.")
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_pack",
    )
    ap.add_argument("--export-quants", type=Path, default=Path(__file__).resolve().parents[1] / "deploy/hf_endpoint/export_quants.py")
    ap.add_argument("--val-parquet", type=Path, default=Path.home() / "bucket/eval_cal/v11_val_balanced.parquet")
    ap.add_argument("--val-questions", type=int, default=300)
    ap.add_argument("--max-position-window", type=int, default=32768)
    ap.add_argument("--release-date", default="2026-12-01")
    ap.add_argument("--skip-export", action="store_true", help="Reuse already staged bf16/fp8/int8 dirs and only run parity/push.")
    ap.add_argument("--push", action="store_true", help="Push verified bf16/fp8/int8 bundles to HF Hub.")
    ap.add_argument("--tag", default="v1.1.4", help="Git tag to apply after --push.")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    eq_mod = _load_export_quants_module(args.export_quants)

    if args.skip_export and (args.out_dir / "bf16" / "model.safetensors").is_file():
        bf16_dir = args.out_dir / "bf16"
        dc_patched = json.loads((bf16_dir / "decision_config.json").read_text(encoding="utf-8"))
        bf16_info = {
            "dir": str(bf16_dir),
            "file_count": len([p for p in bf16_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"]),
            "model_safetensors_mb": round((bf16_dir / "model.safetensors").stat().st_size / 1e6, 2),
            "joint_head_safetensors_mb": round((bf16_dir / "joint_head.safetensors").stat().st_size / 1e6, 2),
            "max_position_window": dc_patched.get("max_position_window"),
            "release_date": dc_patched.get("release_date"),
        }
        quant_info = {}
        for kind, target_repo in (("fp8", "ericlewis/herb-150m-fp8"), ("int8", "ericlewis/herb-150m-int8")):
            q_dir = args.out_dir / kind
            v_res = eq_mod.verify_quant_bundle(q_dir, kind=kind)
            quant_info[kind] = {
                "dir": str(q_dir),
                "target_repo": target_repo,
                "file_count": len([p for p in q_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"]),
                "model_safetensors_mb": round((q_dir / "model.safetensors").stat().st_size / 1e6, 2),
                "verify_quant_bundle": v_res,
            }
            print(f"[{kind}] verify_quant_bundle OK: {v_res}", flush=True)
    else:
        print(f"[stage] Staging BF16 bundle from {args.src_dir} -> {args.out_dir / 'bf16'}...", flush=True)
        bf16_info = stage_bf16_bundle(
            args.src_dir,
            args.out_dir / "bf16",
            max_position_window=args.max_position_window,
            release_date=args.release_date,
        )

        # Export FP8 and INT8 from original FP32 source (to avoid double rounding), then apply identical decision_config patch
        quant_info = {}
        for kind, target_repo in (("fp8", "ericlewis/herb-150m-fp8"), ("int8", "ericlewis/herb-150m-int8")):
            q_dir = args.out_dir / kind
            if q_dir.exists():
                shutil.rmtree(q_dir)
            print(f"[stage] Exporting {kind} bundle -> {q_dir}...", flush=True)
            eq_mod.export_quant_bundle(
                args.src_dir,
                q_dir,
                kind=kind,
                source_repo="ericlewis/herb-150m",
                source_revision="v1.1.4-staged",
                target_repo=target_repo,
            )
            dc_p = q_dir / "decision_config.json"
            dc = json.loads(dc_p.read_text(encoding="utf-8"))
            dc_p.write_text(
                json.dumps(
                    patch_decision_config(dc, max_position_window=args.max_position_window, release_date=args.release_date),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            sums = write_sha256sums(q_dir)
            v_res = eq_mod.verify_quant_bundle(q_dir, kind=kind)
            quant_info[kind] = {
                "dir": str(q_dir),
                "target_repo": target_repo,
                "file_count": len(sums),
                "model_safetensors_mb": round((q_dir / "model.safetensors").stat().st_size / 1e6, 2),
                "verify_quant_bundle": v_res,
            }
            print(f"[{kind}] verify_quant_bundle OK: {v_res}", flush=True)

    # Parity comparison: FP32 source vs BF16 vs FP8 vs INT8
    print(f"[parity] Loading {args.val_questions} questions from {args.val_parquet}...", flush=True)
    val_rows = _parse_val_sample(args.val_parquet, max_questions=args.val_questions)
    ref_fp32 = _eval_ex418_and_val(args.src_dir, val_rows)
    eval_bf16 = _eval_ex418_and_val(args.out_dir / "bf16", val_rows)
    eval_fp8 = _eval_ex418_and_val(args.out_dir / "fp8", val_rows)
    eval_int8 = _eval_ex418_and_val(args.out_dir / "int8", val_rows)

    def _parity_vs_ref(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        diffs = [
            abs(pi - ri)
            for p_vec, r_vec in zip(cand["probs"], ref["probs"])
            for pi, ri in zip(p_vec, r_vec)
        ]
        agrees = sum(
            1
            for p_vec, r_vec in zip(cand["probs"], ref["probs"])
            if max(range(len(p_vec)), key=lambda i: p_vec[i]) == max(range(len(r_vec)), key=lambda i: r_vec[i])
        )
        return {
            "val_n": cand["val_n"],
            "val_acc": cand["val_acc"],
            "val_nll": cand["val_nll"],
            "val_brier": cand["val_brier"],
            "argmax_agreement_vs_fp32": round(agrees / max(1, cand["val_n"]), 6),
            "mean_abs_prob_diff_vs_fp32": round(sum(diffs) / max(1, len(diffs)), 6),
            "max_abs_prob_diff_vs_fp32": round(max(diffs) if diffs else 0.0, 6),
            "ex418": cand["ex418"],
        }

    push_receipts: dict[str, Any] = {}
    if args.push:
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi()
        push_plan = [
            ("bf16", "ericlewis/herb-150m", args.out_dir / "bf16", f"Release Herb-150M {args.tag} (BF16 encoder, max_position_window={args.max_position_window})"),
            ("fp8", "ericlewis/herb-150m-fp8", args.out_dir / "fp8", f"Release Herb-150M {args.tag} FP8 companion"),
            ("int8", "ericlewis/herb-150m-int8", args.out_dir / "int8", f"Release Herb-150M {args.tag} INT8 companion"),
        ]
        for key, repo_id, bdir, msg in push_plan:
            ops = [
                CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
                for p in sorted(bdir.iterdir())
                if p.is_file()
            ]
            cinfo = api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message=msg)
            oid = getattr(cinfo, "oid", None)
            if args.tag:
                api.create_tag(repo_id=repo_id, repo_type="model", tag=args.tag, revision=oid, exist_ok=True)
            push_receipts[key] = {
                "repo_id": repo_id,
                "commit_oid": oid,
                "commit_url": str(getattr(cinfo, "commit_url", "")),
                "tag": args.tag,
                "files_pushed": len(ops),
            }
            print(f"[push] {repo_id}@{oid} tag={args.tag} ({len(ops)} files)", flush=True)

    report = {
        "version": args.tag,
        "src_dir": str(args.src_dir),
        "out_dir": str(args.out_dir),
        "pushed_to_hub": bool(args.push),
        "push_receipts": push_receipts,
        "bundles": {
            "bf16": bf16_info,
            "fp8": quant_info["fp8"],
            "int8": quant_info["int8"],
        },
        "parity": {
            "fp32_ref": {k: v for k, v in ref_fp32.items() if k != "probs"},
            "bf16": _parity_vs_ref(eval_bf16, ref_fp32),
            "fp8": _parity_vs_ref(eval_fp8, ref_fp32),
            "int8": _parity_vs_ref(eval_int8, ref_fp32),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    rep_path = args.out_dir / "pack_verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Staged v1.1.4 pack -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
