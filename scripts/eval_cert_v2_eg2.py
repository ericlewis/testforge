#!/usr/bin/env python3
"""Evaluate an EG2 checkpoint on Cert Suite v2 panels."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from diag_eg2_stage2_ab import fit_dev_and_transfer_to_sealed  # noqa: E402
from diag_eg2_stage2_c import wilson_ci_95  # noqa: E402
from diag_eg2_stage2_d import clopper_pearson_one_sided_upper  # noqa: E402
from eval_cert_v2_prod_baseline import (  # noqa: E402
    summarize_box_eval_outputs,
    summarize_realworld_v2_report,
)
from eval_omni_realworld_demo import evaluate_realworld_demo  # noqa: E402
from testforge.eval.multi_image_box_bench import (  # noqa: E402
    compute_box_iou,
    generate_multi_image_box_suite,
    point_in_box,
)
from testforge.eval.vision_ood_gate import VisionOODItem, make_blank_control_image  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    load_eg2_checkpoint,
    move_model_inputs,
    prepare_eg2_box_input,
    prepare_eg2_decision_batch,
)


def _resolve_case_image(raw_path: str, rel_path: str | None, base_dir: Path) -> Image.Image:
    p = Path(raw_path)
    if not p.is_file():
        p = base_dir / str(rel_path or ("images/" + p.name))
    with Image.open(p) as im:
        return im.convert("RGB")


@torch.inference_mode()
def score_eg2_box_cases(
    model: Any,
    processor: Any,
    cases: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path,
    device: torch.device,
    log_every: int = 100,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run local EG2 Stage-3 box inference and collect metrics identical to prod baseline."""
    model.eval()
    preds: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, c in enumerate(cases, 1):
        cid = str(c["case_id"])
        sc = _resolve_case_image(str(c["scene_path"]), c.get("scene_rel"), base_dir)
        ex = _resolve_case_image(str(c["exemplar_path"]), c.get("exemplar_rel"), base_dir)

        t0 = time.perf_counter()
        box_in = prepare_eg2_box_input(
            processor,
            scene_image=sc,
            exemplar_image=ex,
            instructions=str(c.get("instructions") or "Locate the item matching <ref_exemplar> inside <scene_image>."),
            state=str(c.get("state") or "<scene_image>"),
        )
        dev_in = move_model_inputs(box_in["model_inputs"], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                mode="box",
                model_inputs=dev_in,
                scene_image_idx=box_in["scene_image_idx"],
                ref_image_indices=box_in["ref_image_indices"],
                question_span=box_in["question_span"],
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        pbox = [float(v) for v in out["box"].detach().cpu().tolist()]
        conf = float(out["confidence"].detach().cpu().item())
        conf_logit = float(out["conf_logit"].detach().cpu().item())
        mask_prob = out.get("mask_prob")
        mask_max = float(mask_prob.detach().cpu().max().item()) if mask_prob is not None else conf
        mask_mean = float(mask_prob.detach().cpu().mean().item()) if mask_prob is not None else conf

        preds[cid] = {"box": pbox, "confidence": conf}
        present = bool(c["present"])
        gt = c.get("gt_box")
        iou = compute_box_iou(pbox, gt) if (present and gt is not None) else 0.0
        pt_in = point_in_box(pbox, gt) if (present and gt is not None) else False
        records.append(
            {
                "case_id": cid,
                "present": present,
                "difficulty": str(c.get("difficulty") or c.get("regime") or ("present" if present else "absent")),
                "iou": round(float(iou), 6),
                "point_in": bool(pt_in),
                "confidence": conf,
                "conf_logit": conf_logit,
                "mask_max": mask_max,
                "mask_mean": mask_mean,
            }
        )
        if log_every > 0 and (idx % log_every == 0 or idx == len(cases)):
            print(f"[cert_v2_eg2] box {idx}/{len(cases)} (median_ms={sorted(latencies)[len(latencies)//2]:.1f})", flush=True)

    return preds, records, summarize_box_eval_outputs(cases, preds, records, latencies, errors=0, log_prefix="[cert_v2_eg2]")


def score_box_records_at_threshold(
    records: Sequence[Mapping[str, Any]],
    *,
    threshold_logit: float,
) -> dict[str, Any]:
    """Compute present recall (`iou>=0.5 & conf_logit>=tau`) and absent FP at a locked logit threshold."""
    pos = [r for r in records if r["present"]]
    neg = [r for r in records if not r["present"]]
    n_pos = max(1, len(pos))
    n_neg = max(1, len(neg))
    tau = float(threshold_logit)
    tp_acc50 = sum(1 for r in pos if float(r["conf_logit"]) >= tau and float(r["iou"]) >= 0.50)
    tp_accept = sum(1 for r in pos if float(r["conf_logit"]) >= tau)
    fp = sum(1 for r in neg if float(r["conf_logit"]) >= tau)
    return {
        "threshold_logit": tau,
        "n_present": len(pos),
        "n_absent": len(neg),
        "present_recall_iou50_k": tp_acc50,
        "present_recall_iou50": round(tp_acc50 / n_pos, 5),
        "present_accept_k": tp_accept,
        "present_accept_rate": round(tp_accept / n_pos, 5),
        "absent_fp_k": fp,
        "absent_fp_rate": round(fp / n_neg, 5),
        "absent_fp_cp95_upper": clopper_pearson_one_sided_upper(fp, n_neg, 0.05),
    }


def _augment_transfer_cp95(
    records: Sequence[Mapping[str, Any]],
    transfer: dict[str, Any],
) -> dict[str, Any]:
    """Attach exact 95% Clopper-Pearson upper bounds to frozen-threshold transfer blocks."""
    n_neg = sum(1 for r in records if not r["present"])
    n_pos = sum(1 for r in records if r["present"])
    for key, blk in (transfer.get("sealed_zero_leak_transfer") or {}).items():
        if not isinstance(blk, dict):
            continue
        fp_cnt_str = str(blk.get("absent_fp_count") or "0/0")
        k_fp = int(fp_cnt_str.split("/", 1)[0])
        blk["absent_fp_cp95_upper"] = clopper_pearson_one_sided_upper(k_fp, max(1, n_neg), 0.05)
        k_tp = int(round(float(blk.get("gated_acc50", 0.0)) * n_pos))
        blk["gated_acc50_ci95"] = list(wilson_ci_95(k_tp, max(1, n_pos)))
    return transfer


@torch.inference_mode()
def _predict_eg2_probs_batch(
    model: Any,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 8,
    apply_calibration: bool = True,
) -> list[dict[str, float]]:
    model.eval()
    results: list[dict[str, float]] = []
    bs = max(1, int(batch_size))
    cfg = getattr(model, "config", None)
    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        batch = prepare_eg2_decision_batch(processor, chunk)
        dev_in = move_model_inputs(batch["model_inputs"], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                mode="decisions",
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=batch["q_types"].to(device=device),
            )
        logits = out["logits"].detach().float().cpu()
        opt_mask = out["opt_mask"].detach().cpu()
        if apply_calibration and cfg is not None:
            logits = apply_eg2_modality_type_calibrator(
                logits,
                batch["q_types"],
                opt_mask,
                cfg,
                [infer_eg2_item_modality(it) for it in chunk],
            )
        for bi, keys in enumerate(batch["opt_keys"]):
            k = len(keys)
            valid = logits[bi, :k].masked_fill(~opt_mask[bi, :k], -1e4)
            probs = torch.softmax(valid, dim=-1).tolist()
            results.append({str(key): float(p) for key, p in zip(keys, probs)})
    return results


def score_realworld_v2_eg2(
    model: Any,
    processor: Any,
    manifest_path: Path,
    *,
    device: torch.device,
    label: str = "eg2_checkpoint",
    batch_size: int = 8,
    score_fn_override: Callable[[Sequence[Mapping[str, Any]]], list[dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Evaluate EG2 checkpoint on paired real/blank/swap `realworld_multimodal_v2`."""
    items = load_realworld_v2_as_ood_items(manifest_path)
    n = len(items)

    def _to_row(it: VisionOODItem, img: Image.Image) -> dict[str, Any]:
        opts = it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"}
        return {"state": it.state, "question": it.question, "options": opts, "kind": it.kind, "images": [img]}

    real_rows = [_to_row(it, it.image) for it in items]
    blank_rows = [_to_row(it, make_blank_control_image(it.image)) for it in items]
    swap_rows = [_to_row(it, items[(i + max(1, n // 3)) % n].image) for i, it in enumerate(items)]

    if score_fn_override is not None:
        real_maps = score_fn_override(real_rows)
        blank_maps = score_fn_override(blank_rows)
        swap_maps = score_fn_override(swap_rows)
    else:
        real_maps = _predict_eg2_probs_batch(model, processor, real_rows, device=device, batch_size=batch_size)
        blank_maps = _predict_eg2_probs_batch(model, processor, blank_rows, device=device, batch_size=batch_size)
        swap_maps = _predict_eg2_probs_batch(model, processor, swap_rows, device=device, batch_size=batch_size)

    def _vec(it: VisionOODItem, pm: Mapping[str, float]) -> list[float]:
        return [float(pm.get(k, 0.0)) for k in it.option_keys]

    lookup: dict[int, tuple[list[float], list[float], list[float]]] = {}
    for it, rm, bm, sm in zip(items, real_maps, blank_maps, swap_maps):
        lookup[id(it.image)] = (_vec(it, rm), _vec(it, bm), _vec(it, sm))
    item_by_id = {it.item_id: (it, idx) for idx, it in enumerate(items)}

    def _score_cached(it: VisionOODItem, img: Image.Image) -> list[float]:
        idx = item_by_id[it.item_id][1]
        if img is it.image:
            return _vec(it, real_maps[idx])
        return _vec(it, blank_maps[idx])

    rw_res = evaluate_realworld_demo(items, _score_cached, label=label)
    summarize_realworld_v2_report(rw_res, manifest_path)

    swap_hits = 0
    swap_flips = 0
    for it, rm, sm in zip(items, real_maps, swap_maps):
        rp = _vec(it, rm)
        sp = _vec(it, sm)
        r_idx = max(range(len(rp)), key=lambda i: rp[i])
        s_idx = max(range(len(sp)), key=lambda i: sp[i])
        swap_hits += int(it.option_keys[s_idx] == it.gold_label)
        swap_flips += int(r_idx != s_idx)
    swap_acc = swap_hits / max(1, n)
    rw_res["swap_acc"] = round(swap_acc, 4)
    rw_res["real_minus_swap_lift_pp"] = round((float(rw_res["real_acc"]) - swap_acc) * 100.0, 2)
    rw_res["swap_flip_rate"] = round(swap_flips / max(1, n), 4)
    return rw_res


def render_eg2_cert_v2_markdown(
    report: Mapping[str, Any],
    *,
    prod: Mapping[str, Any] | None = None,
) -> str:
    rb = report["real_box_cert_v2"]["raw_metrics"]
    rm = report["real_box_cert_v2"]
    rx_0 = rm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
    rx_p = rm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["platt_p05_frozen"]
    rcal = rm["disjoint_dev_transfer"]["calibration_metrics_sealed_frozen"]
    platt = rm["disjoint_dev_transfer"]["platt_params_fit_on_dev"]

    pb = report["multi_image_box_cert_v2"]["raw_metrics"]
    pm = report["multi_image_box_cert_v2"]
    px_0 = pm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
    px_p = pm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["platt_p05_frozen"]

    cb = report["combined_box_cert_v2"]
    cx_0 = cb["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
    cx_p = cb["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["platt_p05_frozen"]

    rw = report["realworld_multimodal_v2"]
    lines = [
        f"# Cert Suite v2 Baseline — `{report['model_label']}` (`{report['checkpoint_dir']}`)",
        "",
        f"- **Timestamp:** `{report['timestamp_utc']}` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a={platt['a']:.4f}`, `b={platt['b']:.4f}`, `tau_dev_0fp={rx_0['threshold_logit']:.5f}`, `tau_platt_p05={rx_p['threshold_logit']:.5f}`",
        f"- **`real_box_cert_v2` (`{rb['n_present']}+{rb['n_absent']}`):**",
        f"  - Geometry-only: Raw Acc@50 `{rb['acc50']*100:.2f}%` (95% CI `[{rm['raw_acc50_ci95'][0]*100:.1f}%, {rm['raw_acc50_ci95'][1]*100:.1f}%]`), Acc@75 `{rb['acc75']*100:.2f}%`, PointAcc `{rb['point_acc']*100:.2f}%`, mIoU `{rb['miou']:.4f}`, AUROC `{rm['auroc']:.5f}`, Absent FP@0.50 raw `{rm['absent_fp_050_k']}/{rm['absent_fp_050_n']}` (`CP95 UB={rm['absent_fp_050_cp95_upper']*100:.2f}%`)",
        f"  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `{rx_0['gated_acc50']*100:.2f}%`**, gated_point_acc `{rx_0['gated_point_acc']*100:.2f}%`, **absent_fp `{rx_0['absent_fp_count']}` (`{rx_0['absent_fp_rate']*100:.2f}%`, `CP95 UB={rx_0['absent_fp_cp95_upper']*100:.2f}%`)**, pos_abstain `{rx_0['pos_abstain_rate']*100:.2f}%`",
        f"  - Disjoint-dev frozen `platt_p05`: gated_acc50 `{rx_p['gated_acc50']*100:.2f}%`, absent_fp `{rx_p['absent_fp_count']}` (`{rx_p['absent_fp_rate']*100:.2f}%`, `CP95 UB={rx_p['absent_fp_cp95_upper']*100:.2f}%`), ECE `{rcal['raw']['ece']:.5f} -> {rcal['platt_frozen_transfer']['ece']:.5f}`, Brier `{rcal['raw']['brier']:.5f} -> {rcal['platt_frozen_transfer']['brier']:.5f}`",
        f"- **`multi_image_box_cert_v2` (`{pb['n_present']}+{pb['n_absent']}`):** Raw Acc@50 `{pb['acc50']*100:.2f}%`, PointAcc `{pb['point_acc']*100:.2f}%`, mIoU `{pb['miou']:.4f}`, AUROC `{pm['auroc']:.5f}`, Absent FP@0.50 raw `{pm['absent_fp_050_k']}/{pm['absent_fp_050_n']}` | `tau_dev_0fp` gated_acc50 `{px_0['gated_acc50']*100:.2f}%`, absent_fp `{px_0['absent_fp_count']}` (`CP95 UB={px_0['absent_fp_cp95_upper']*100:.2f}%`) | `platt_p05` gated_acc50 `{px_p['gated_acc50']*100:.2f}%`, absent_fp `{px_p['absent_fp_count']}`",
        f"- **Combined Box (`{cb['n_present']}+{cb['n_absent']}`):** Absent FP@0.50 raw `{cb['absent_fp_050_k']}/{cb['n_absent']}` (`CP95 UB={cb['absent_fp_050_cp95_upper']*100:.2f}%`) | `tau_dev_0fp` gated_acc50 `{cx_0['gated_acc50']*100:.2f}%`, absent_fp `{cx_0['absent_fp_count']}` (`{cx_0['absent_fp_rate']*100:.2f}%`, `CP95 UB={cx_0['absent_fp_cp95_upper']*100:.2f}%`), pos_abstain `{cx_0['pos_abstain_rate']*100:.2f}%` | `platt_p05` gated_acc50 `{cx_p['gated_acc50']*100:.2f}%`, absent_fp `{cx_p['absent_fp_count']}` (`CP95 UB={cx_p['absent_fp_cp95_upper']*100:.2f}%`)",
        f"- **`realworld_multimodal_v2` (`{rw['n']}` paired):** Real `{rw['real_acc']*100:.2f}%` (95% CI `[{rw['real_acc_ci95'][0]*100:.1f}%, {rw['real_acc_ci95'][1]*100:.1f}%]`) vs Blank `{rw['blank_acc']*100:.2f}%` (Lift `{rw['real_minus_blank_lift_pp']:+.2f}pp`, Flip `{rw['flip_rate']*100:.1f}%`) vs Swap `{rw['swap_acc']*100:.2f}%` (Lift `{rw['real_minus_swap_lift_pp']:+.2f}pp`, SwapFlip `{rw['swap_flip_rate']*100:.1f}%`)",
        "",
        "| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bm, v in (rw.get("by_benchmark") or {}).items():
        lines.append(
            f"| `{bm}` | {v['n']} | {v['real_acc']*100:.1f}% `[{v['real_acc_ci95'][0]*100:.1f},{v['real_acc_ci95'][1]*100:.1f}]` | {v['blank_acc']*100:.1f}% | {v['lift_pp']:+.1f}pp | {v['flip_rate']*100:.1f}% |"
        )

    if prod is not None:
        prb = prod["real_box_cert_v2"]["raw_metrics"]
        prm = prod["real_box_cert_v2"]
        prx = prm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
        ppb = prod["multi_image_box_cert_v2"]["raw_metrics"]
        ppm = prod["multi_image_box_cert_v2"]
        ppx = ppm["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
        pcb = prod["combined_box_cert_v2"]
        pcx = pcb["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
        prw = prod["realworld_multimodal_v2"]
        model_label = str(report["model_label"])
        lines.extend([
            "",
            f"## Apples-to-Apples Comparison: Live `herb-omni-v3` vs `{model_label}`",
            "",
            f"| Panel & Metric | Live `herb-omni-v3` | `{model_label}` | Delta (EG2 - Prod) |",
            "|---|---:|---:|---:|",
            f"| `real_box_cert_v2` Raw Acc@50 (`160`) | {prb['acc50']*100:.2f}% | {rb['acc50']*100:.2f}% | {(rb['acc50']-prb['acc50'])*100:+.2f}pp |",
            f"| `real_box_cert_v2` PointAcc / mIoU | {prb['point_acc']*100:.2f}% / {prb['miou']:.4f} | {rb['point_acc']*100:.2f}% / {rb['miou']:.4f} | {(rb['point_acc']-prb['point_acc'])*100:+.2f}pp / {rb['miou']-prb['miou']:+.4f} |",
            f"| `real_box_cert_v2` AUROC | {prm['auroc']:.5f} | {rm['auroc']:.5f} | {rm['auroc']-prm['auroc']:+.5f} |",
            f"| `real_box_cert_v2` Absent FP@0.50 Raw (`k/{rm['absent_fp_050_n']}`) | {prm['absent_fp_050_k']}/{prm['absent_fp_050_n']} ({prm['absent_fp_050_k']/max(1, prm['absent_fp_050_n'])*100:.2f}%) | {rm['absent_fp_050_k']}/{rm['absent_fp_050_n']} ({rm['absent_fp_050_k']/max(1, rm['absent_fp_050_n'])*100:.2f}%) | {(rm['absent_fp_050_k']/max(1, rm['absent_fp_050_n'])-prm['absent_fp_050_k']/max(1, prm['absent_fp_050_n']))*100:+.2f}pp |",
            f"| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | {prx['gated_acc50']*100:.2f}% | {rx_0['gated_acc50']*100:.2f}% | {(rx_0['gated_acc50']-prx['gated_acc50'])*100:+.2f}pp |",
            f"| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | {prx['absent_fp_count']} ({prx['absent_fp_rate']*100:.2f}%) | {rx_0['absent_fp_count']} ({rx_0['absent_fp_rate']*100:.2f}%, UB {rx_0['absent_fp_cp95_upper']*100:.2f}%) | {(rx_0['absent_fp_rate']-prx['absent_fp_rate'])*100:+.2f}pp |",
            f"| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | {ppb['acc50']*100:.2f}% | {pb['acc50']*100:.2f}% | {(pb['acc50']-ppb['acc50'])*100:+.2f}pp |",
            f"| `multi_image_box_cert_v2` AUROC | {ppm['auroc']:.5f} | {pm['auroc']:.5f} | {pm['auroc']-ppm['auroc']:+.5f} |",
            f"| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | {ppx['gated_acc50']*100:.2f}% / {ppx['absent_fp_count']} | {px_0['gated_acc50']*100:.2f}% / {px_0['absent_fp_count']} | {(px_0['gated_acc50']-ppx['gated_acc50'])*100:+.2f}pp |",
            f"| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | {pcx['gated_acc50']*100:.2f}% / {pcx['absent_fp_count']} ({pcx['absent_fp_rate']*100:.2f}%) | {cx_0['gated_acc50']*100:.2f}% / {cx_0['absent_fp_count']} ({cx_0['absent_fp_rate']*100:.2f}%, UB {cx_0['absent_fp_cp95_upper']*100:.2f}%) | {(cx_0['gated_acc50']-pcx['gated_acc50'])*100:+.2f}pp |",
            f"| `realworld_multimodal_v2` Real / Blank (`160`) | {prw['real_acc']*100:.2f}% / {prw['blank_acc']*100:.2f}% ({prw['real_minus_blank_lift_pp']:+.2f}pp) | {rw['real_acc']*100:.2f}% / {rw['blank_acc']*100:.2f}% ({rw['real_minus_blank_lift_pp']:+.2f}pp) | {(rw['real_acc']-prw['real_acc'])*100:+.2f}pp |",
            f"| `realworld_multimodal_v2` Blank Flip Rate | {prw['flip_rate']*100:.1f}% | {rw['flip_rate']*100:.1f}% | {(rw['flip_rate']-prw['flip_rate'])*100:+.1f}pp |",
        ])
    return "\n".join(lines) + "\n"


def run_cert_v2_eg2_eval(
    *,
    ckpt_dir: Path,
    cert_dir: Path,
    out_json: Path,
    out_md: Path,
    fallback_backbone: str = DEFAULT_EG2_MODEL_ID,
    model_label: str = "eg2_checkpoint",
    prod_baseline_json: Path | None = None,
    device_str: str = "cuda",
    batch_size: int = 8,
    model_and_proc: tuple[Any, Any] | None = None,
    rw_score_override: Callable[[Sequence[Mapping[str, Any]]], list[dict[str, float]]] | None = None,
    fixed_threshold_logits: Sequence[float] = (0.0,),
) -> dict[str, Any]:
    cert_dir = Path(cert_dir).expanduser()
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    if model_and_proc is not None:
        model, proc = model_and_proc
    else:
        model, proc = load_eg2_checkpoint(
            ckpt_dir,
            fallback_backbone_path=fallback_backbone,
            dtype=dtype,
            device=dev,
        )

    with tempfile.TemporaryDirectory() as tmpd:
        dev_dir = Path(tmpd) / "dev_cal_v2"
        dev_cases = [
            c.to_dict()
            for c in generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=20261209, split="dev_cal_v2")
        ]
        _, dev_recs, dev_meta = score_eg2_box_cases(model, proc, dev_cases, base_dir=dev_dir, device=dev, log_every=150)

    real_dir = cert_dir / "real_box_cert_v2"
    real_cases = [json.loads(ln) for ln in (real_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, real_recs, real_meta = score_eg2_box_cases(model, proc, real_cases, base_dir=real_dir, device=dev)
    real_dev_xfer = _augment_transfer_cp95(real_recs, fit_dev_and_transfer_to_sealed(dev_recs, real_recs))
    taus = [0.0] + [float(t) for t in fixed_threshold_logits if abs(float(t)) > 1e-9]
    real_fixed = {f"{t:.5f}": score_box_records_at_threshold(real_recs, threshold_logit=t) for t in taus}

    proc_dir = cert_dir / "multi_image_box_cert_v2"
    proc_cases = [json.loads(ln) for ln in (proc_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, proc_recs, proc_meta = score_eg2_box_cases(model, proc, proc_cases, base_dir=proc_dir, device=dev)
    proc_dev_xfer = _augment_transfer_cp95(proc_recs, fit_dev_and_transfer_to_sealed(dev_recs, proc_recs))
    proc_fixed = {f"{t:.5f}": score_box_records_at_threshold(proc_recs, threshold_logit=t) for t in taus}

    comb_recs = real_recs + proc_recs
    comb_dev_xfer = _augment_transfer_cp95(comb_recs, fit_dev_and_transfer_to_sealed(dev_recs, comb_recs))
    k_comb_050 = sum(1 for r in comb_recs if not r["present"] and float(r["confidence"]) >= 0.5)
    n_comb_neg = sum(1 for r in comb_recs if not r["present"])

    rw_res = score_realworld_v2_eg2(
        model,
        proc,
        cert_dir / "realworld_multimodal_v2" / "manifest.jsonl",
        device=dev,
        label=model_label,
        batch_size=batch_size,
        score_fn_override=rw_score_override,
    )

    prod_data: Mapping[str, Any] | None = None
    if prod_baseline_json is not None and Path(prod_baseline_json).expanduser().is_file():
        prod_data = json.loads(Path(prod_baseline_json).expanduser().read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "schema_version": "cert_v2_eg2_baseline_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_label": model_label,
        "checkpoint_dir": str(ckpt_dir),
        "dev_cal_v2": dev_meta,
        "real_box_cert_v2": {**real_meta, "disjoint_dev_transfer": real_dev_xfer, "fixed_thresholds": real_fixed},
        "multi_image_box_cert_v2": {**proc_meta, "disjoint_dev_transfer": proc_dev_xfer, "fixed_thresholds": proc_fixed},
        "combined_box_cert_v2": {
            "n_present": sum(1 for r in comb_recs if r["present"]),
            "n_absent": n_comb_neg,
            "absent_fp_050_k": k_comb_050,
            "absent_fp_050_rate": round(k_comb_050 / max(1, n_comb_neg), 5),
            "absent_fp_050_cp95_upper": clopper_pearson_one_sided_upper(k_comb_050, max(1, n_comb_neg), 0.05),
            "disjoint_dev_transfer": comb_dev_xfer,
        },
        "realworld_multimodal_v2": rw_res,
    }
    if prod_data is not None:
        report["prod_baseline_ref"] = str(prod_baseline_json)

    md_text = render_eg2_cert_v2_markdown(report, prod=prod_data)
    out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    out_md.expanduser().parent.mkdir(parents=True, exist_ok=True)
    out_json.expanduser().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.expanduser().write_text(md_text, encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--cert-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--fallback-backbone", type=str, default=DEFAULT_EG2_MODEL_ID)
    ap.add_argument("--model-label", type=str, default="eg2_checkpoint")
    ap.add_argument("--prod-baseline-json", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fixed-threshold-logits", type=float, nargs="*", default=[0.0])
    args = ap.parse_args()
    run_cert_v2_eg2_eval(
        ckpt_dir=args.ckpt_dir,
        cert_dir=args.cert_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        fallback_backbone=args.fallback_backbone,
        model_label=args.model_label,
        prod_baseline_json=args.prod_baseline_json,
        device_str=args.device,
        batch_size=args.batch_size,
        fixed_threshold_logits=args.fixed_threshold_logits,
    )
    print(Path(args.out_md).read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
