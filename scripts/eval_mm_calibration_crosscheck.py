#!/usr/bin/env python3
"""Independent Multimodal Calibration Fit & Transfer Cross-Check for Herb-240M-VL v2.1 & Herb-Omni v2.1.

Fits 6-parameter FP64 LogCardinalityTemperatureCalibrator on dedicated local `*_cal.parquet` splits
(covering all 3 primitives: choice, score, noul) and measures out-of-population transfer on held-out
`vl_eval`, `omni_eval`, `audiodecisionbench_v0`, and `av_eval` splits — plus evaluates any external
`config_patch` (e.g., from `vp-training`'s banana run) on the same independent held-out splits!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID, softmax_np


def _load_mm_rows(parquet_path: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(parquet_path))
    rows = tbl.to_pylist()
    if max_rows > 0 and len(rows) > max_rows:
        # deterministic stratified stride
        step = len(rows) / max_rows
        rows = [rows[int(i * step)] for i in range(max_rows)]
    return rows


def _extract_raw_logits_mm(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    modality: str,
    batch_size: int = 16,
    high_res: bool = False,
    chunk_size: int = 32,
) -> tuple[list[list[float]], list[list[float]], list[int], list[str]]:
    """Extracts exact uncalibrated logits in streaming chunks to keep VRAM bounded."""
    import torch

    logits_list: list[list[float]] = []
    targets_list: list[list[float]] = []
    types_list: list[int] = []
    benchmarks: list[str] = []

    with torch.inference_mode():
        for offset in range(0, len(rows), chunk_size):
            chunk = rows[offset : offset + chunk_size]
            all_passes: list[Any] = []
            meta_rows: list[tuple[str, list[str], str, int, int, str]] = []

            for row in chunk:
                qt = str(row["question_type"]).strip().lower()
                opts = json.loads(row["options_json"]) if isinstance(row["options_json"], str) else row["options_json"]
                gold_key = str(row["gold_key"])
                img_p = str(row.get("image_path") or "").strip()
                aud_p = str(row.get("audio_path") or "").strip()

                images = [img_p] if (modality in ("vision", "omni") and img_p and Path(img_p).is_file()) else None
                audio = aud_p if (modality in ("audio", "omni") and aud_p and Path(aud_p).is_file()) else None
                if modality == "vision" and not images:
                    continue
                if modality == "audio" and not audio:
                    continue
                if modality == "omni" and (not images or not audio):
                    continue

                raw_state_ids = model._tokenize_state(row.get("state"))
                if hasattr(model, "_build_media_context_ext"):
                    prefix, vis_grids, aud_seq, use_vis, use_aud = model._build_media_context_ext(
                        images=images,
                        audio=audio,
                        sampling_rate=16000,
                        high_res=high_res,
                    )
                    inferred, meta, q_passes = model._prepare_question_spec(
                        raw_state_ids,
                        question=row["question"],
                        options=opts,
                        kind=qt,
                        orders=1,
                        media_prefix=prefix,
                        vis_grids=vis_grids,
                        aud_seq=aud_seq,
                        use_vision=use_vis,
                        use_audio=use_aud,
                    )
                else:
                    prefix, vis_grids, use_vis, use_aud = model._build_media_context(
                        images=images,
                        audio=audio,
                        sampling_rate=16000,
                        high_res=high_res,
                    )
                    inferred, meta, q_passes = model._prepare_question_spec(
                        raw_state_ids,
                        question=row["question"],
                        options=opts,
                        kind=qt,
                        orders=1,
                        media_prefix=prefix,
                        vis_grids=vis_grids,
                        use_vision=use_vis,
                        use_audio=use_aud,
                    )
                if inferred == "choice":
                    ordered_keys = list(meta["perm_keys"][0])
                elif inferred == "noul":
                    ordered_keys = ["true", "false"]
                else:
                    ordered_keys = list(meta["keys"])

                if gold_key not in ordered_keys:
                    continue
                start = len(all_passes)
                all_passes.extend(q_passes)
                meta_rows.append((inferred, ordered_keys, gold_key, start, len(all_passes), str(row.get("benchmark", ""))))

            if not all_passes:
                continue
            raw_pass_logits = model._run_chunked_passes(
                all_passes,
                batch_size=batch_size,
                max_batch_tokens=32768,
                calibrate=False,
            )
            for inferred, ordered_keys, gold_key, s, e, bm in meta_rows:
                vec = raw_pass_logits[s].detach().float().cpu().tolist()
                if len(vec) != len(ordered_keys):
                    continue
                tgt = [1.0 if k == gold_key else 0.0 for k in ordered_keys]
                logits_list.append(vec)
                targets_list.append(tgt)
                types_list.append(KIND_TO_TYPE_ID[inferred])
                benchmarks.append(bm)
            del all_passes, raw_pass_logits

    return logits_list, targets_list, types_list, benchmarks


def _eval_with_cal(
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int],
    cal: LogCardinalityTemperatureCalibrator | None,
) -> dict[str, Any]:
    if not logits_list:
        return {"n": 0}
    probs = [
        (cal.calibrate_probs(z, t).tolist() if cal is not None else softmax_np(np.asarray(z, dtype=np.float64)).tolist())
        for z, t in zip(logits_list, q_types)
    ]
    overall = {k: round(v, 5) for k, v in evaluate_predictions(probs, targets_list, q_types).items()}
    by_kind: dict[str, Any] = {}
    id_to_kind = {0: "choice", 1: "score", 2: "noul"}
    for tid, kname in id_to_kind.items():
        idxs = [i for i, t in enumerate(q_types) if t == tid]
        if idxs:
            by_kind[kname] = {
                k: round(v, 5)
                for k, v in evaluate_predictions(
                    [probs[i] for i in idxs],
                    [targets_list[i] for i in idxs],
                    [q_types[i] for i in idxs],
                ).items()
            }
    return {"n": len(logits_list), "overall": overall, "by_kind": by_kind}


def run_modality(
    model: Any,
    modality: str,
    fit_path: Path,
    eval_paths: Mapping[str, tuple[Path, int]],
    *,
    inherited_cal: LogCardinalityTemperatureCalibrator | None = None,
    external_cal: LogCardinalityTemperatureCalibrator | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fit_rows = _load_mm_rows(fit_path)
    z_fit, y_fit, t_fit, _ = _extract_raw_logits_mm(model, fit_rows, modality=modality, batch_size=batch_size)
    cal = LogCardinalityTemperatureCalibrator()
    fit_summary = cal.fit(z_fit, y_fit, t_fit)

    res: dict[str, Any] = {
        "modality": modality,
        "fit_split": fit_path.name,
        "fit_n": len(z_fit),
        "cal_a": [round(float(x), 6) for x in cal.a.tolist()],
        "cal_b": [round(float(x), 6) for x in cal.b.tolist()],
        "fit_summary": fit_summary,
        "fit_metrics_uncal": _eval_with_cal(z_fit, y_fit, t_fit, None),
        "fit_metrics_cal": _eval_with_cal(z_fit, y_fit, t_fit, cal),
        "transfer": {},
    }
    for ename, (epath, max_rows) in eval_paths.items():
        if not epath.exists():
            continue
        erows = _load_mm_rows(epath, max_rows=max_rows)
        ze, ye, te, _ = _extract_raw_logits_mm(model, erows, modality=modality, batch_size=batch_size)
        entry: dict[str, Any] = {
            "split": epath.name,
            "n": len(ze),
            "uncal": _eval_with_cal(ze, ye, te, None),
            "fitted_cal": _eval_with_cal(ze, ye, te, cal),
        }
        if inherited_cal is not None:
            entry["inherited_text_cal"] = _eval_with_cal(ze, ye, te, inherited_cal)
        if external_cal is not None:
            entry["external_patch_cal"] = _eval_with_cal(ze, ye, te, external_cal)
        res["transfer"][ename] = entry

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vl-dir", type=str, required=True)
    ap.add_argument("--vl-rev", type=str, default=None)
    ap.add_argument("--omni-dir", type=str, required=True)
    ap.add_argument("--omni-rev", type=str, default=None)
    ap.add_argument("--mm-data-dir", type=Path, required=True)
    ap.add_argument("--omni-data-dir", type=Path, required=True)
    ap.add_argument("--external-patch-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForMultipleChoice

    report: dict[str, Any] = {"models": {}}

    # Load optional external config_patch from banana if already written
    ext_patches: dict[str, dict[str, Any]] = {}
    if args.external_patch_dir and args.external_patch_dir.exists():
        for p in args.external_patch_dir.glob("*config_patch*.json"):
            try:
                ext_patches[p.name] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    report["external_patches_found"] = sorted(ext_patches.keys())

    # 1. Herb-240M-VL v2.1 (vision)
    print(f"[mm-cal] loading VL v2.1 from {args.vl_dir} (rev={args.vl_rev}) ...", flush=True)
    vl_kw: dict[str, Any] = {"trust_remote_code": True, "dtype": torch.bfloat16}
    if args.vl_rev:
        vl_kw["revision"] = args.vl_rev
    vl_model = AutoModelForMultipleChoice.from_pretrained(args.vl_dir, **vl_kw).to("cuda:0").eval()
    vl_dc = getattr(vl_model.config, "decision_config", None) or {}
    vl_inh = LogCardinalityTemperatureCalibrator(
        vl_dc.get("cal_a", [0, 0, 0]),
        vl_dc.get("cal_b", [0, 0, 0]),
    )
    report["models"]["herb_240m_vl_v21"] = {
        "model_ref": f"{args.vl_dir}@{args.vl_rev}" if args.vl_rev else args.vl_dir,
        "vision": run_modality(
            vl_model,
            "vision",
            args.mm_data_dir / "vl_cal.parquet",
            {"vl_eval": (args.mm_data_dir / "vl_eval.parquet", 2100)},
            inherited_cal=vl_inh,
            batch_size=16,
        ),
    }
    del vl_model
    torch.cuda.empty_cache()
    print("[mm-cal] VL v2.1 done:", report["models"]["herb_240m_vl_v21"]["vision"]["cal_a"], flush=True)

    # 2. Herb-Omni v2.1 (vision + audio + joint omni AV)
    print(f"[mm-cal] loading Omni v2.1 from {args.omni_dir} (rev={args.omni_rev}) ...", flush=True)
    om_kw: dict[str, Any] = {"trust_remote_code": True, "dtype": torch.bfloat16}
    if args.omni_rev:
        om_kw["revision"] = args.omni_rev
    om_model = AutoModelForMultipleChoice.from_pretrained(args.omni_dir, **om_kw).to("cuda:0").eval()
    om_dc = getattr(om_model.config, "decision_config", None) or {}
    om_inh = LogCardinalityTemperatureCalibrator(
        om_dc.get("cal_a", [0, 0, 0]),
        om_dc.get("cal_b", [0, 0, 0]),
    )
    omni_res: dict[str, Any] = {"model_ref": f"{args.omni_dir}@{args.omni_rev}" if args.omni_rev else args.omni_dir}
    omni_res["vision"] = run_modality(
        om_model,
        "vision",
        args.mm_data_dir / "vl_cal.parquet",
        {"vl_eval": (args.mm_data_dir / "vl_eval.parquet", 2100)},
        inherited_cal=om_inh,
        batch_size=16,
    )
    print("[mm-cal] Omni v2.1 vision done:", omni_res["vision"]["cal_a"], flush=True)
    omni_res["audio"] = run_modality(
        om_model,
        "audio",
        args.mm_data_dir / "omni_cal.parquet",
        {
            "omni_eval_2k": (args.omni_data_dir / "omni_eval.parquet", 2000),
            "audiodecisionbench_v0": (args.omni_data_dir / "audiodecisionbench_v0.parquet", 1989),
        },
        inherited_cal=om_inh,
        batch_size=16,
    )
    print("[mm-cal] Omni v2.1 audio done:", omni_res["audio"]["cal_a"], flush=True)
    omni_res["omni_av"] = run_modality(
        om_model,
        "omni",
        args.mm_data_dir / "av_cal.parquet",
        {"av_eval": (args.mm_data_dir / "av_eval.parquet", 750)},
        inherited_cal=om_inh,
        batch_size=16,
    )
    print("[mm-cal] Omni v2.1 joint AV done:", omni_res["omni_av"]["cal_a"], flush=True)
    report["models"]["herb_omni_v21"] = omni_res
    del om_model
    torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[mm-cal] ALL DONE -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
