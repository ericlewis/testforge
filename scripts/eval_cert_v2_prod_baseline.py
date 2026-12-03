#!/usr/bin/env python3
"""Evaluate live prod `herb-omni-v3` on Cert Suite v2 panels (`real_box_cert_v2`, `multi_image_box_cert_v2`, `realworld_multimodal_v2`)."""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from diag_eg2_stage2_ab import (  # noqa: E402
    fit_dev_and_transfer_to_sealed,
    summarize_box_confidence_audit,
)
from diag_eg2_stage2_c import wilson_ci_95  # noqa: E402
from diag_eg2_stage2_d import clopper_pearson_one_sided_upper  # noqa: E402
from eval_omni_realworld_demo import evaluate_realworld_demo, make_http_scorer  # noqa: E402
from testforge.eval.multi_image_box_bench import (  # noqa: E402
    compute_box_iou,
    generate_multi_image_box_suite,
    point_in_box,
    score_multi_image_box_predictions,
)
from verify_live_adapters_parity import _post_systemone  # noqa: E402

DEFAULT_PROD_ENDPOINT = "https://6b1085b2daa94b9ec16133a0.endpoints.huggingface.cloud/v1/systemone"


def _file_b64(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    fmt = "jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "png"
    return fmt, base64.b64encode(raw).decode("ascii")


def _logit_from_conf(conf: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, float(conf)))
    return float(math.log(p / (1.0 - p)))


def summarize_box_eval_outputs(
    cases: Sequence[Mapping[str, Any]],
    preds: Mapping[str, Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    latencies: Sequence[float] = (),
    *,
    errors: int = 0,
    log_prefix: str = "[cert_v2_prod]",
) -> dict[str, Any]:
    """Compute unified raw box geometry + AUROC + frozen-0.50 absent FP metrics."""
    del log_prefix
    summary = score_multi_image_box_predictions(cases, preds)
    audit = summarize_box_confidence_audit(records)
    lat_sorted = sorted(latencies)
    p50 = round(lat_sorted[len(lat_sorted) // 2], 2) if lat_sorted else 0.0
    n_neg = int(summary["n_absent"])
    n_pos = int(summary["n_present"])
    k_fp50 = sum(1 for r in records if not r["present"] and float(r["confidence"]) >= 0.5)
    k_tp50 = sum(1 for r in records if r["present"] and float(r["iou"]) >= 0.5)
    return {
        "errors": errors,
        "median_e2e_ms": p50,
        "raw_metrics": summary,
        "auroc": audit["auroc_pos_vs_neg"],
        "raw_acc50_ci95": list(wilson_ci_95(k_tp50, max(1, n_pos))),
        "absent_fp_050_k": k_fp50,
        "absent_fp_050_n": n_neg,
        "absent_fp_050_cp95_upper": clopper_pearson_one_sided_upper(k_fp50, max(1, n_neg), 0.05),
        "threshold_audit": audit,
    }


def summarize_realworld_v2_report(
    rw_res: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    """Augment `evaluate_realworld_demo` output with Wilson 95% CIs and per-benchmark breakdown."""
    n_rw = int(rw_res["n"])
    rw_hits = int(round(rw_res["real_acc"] * n_rw))
    rw_res["real_acc_ci95"] = list(wilson_ci_95(rw_hits, max(1, n_rw)))

    rw_manifest_map = {
        json.loads(ln)["item_id"]: json.loads(ln)["benchmark"]
        for ln in Path(manifest_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    by_bench: dict[str, dict[str, int]] = {}
    for ex in rw_res.get("examples") or []:
        bm = rw_manifest_map.get(ex["item_id"], "unknown")
        b = by_bench.setdefault(bm, {"n": 0, "real_ok": 0, "blank_ok": 0, "flips": 0})
        b["n"] += 1
        b["real_ok"] += int(bool(ex["real_ok"]))
        b["blank_ok"] += int(bool(ex["blank_ok"]))
        b["flips"] += int(bool(ex["flipped"]))
    rw_res["by_benchmark"] = {
        bm: {
            "n": v["n"],
            "real_acc": round(v["real_ok"] / max(1, v["n"]), 4),
            "real_acc_ci95": list(wilson_ci_95(v["real_ok"], max(1, v["n"]))),
            "blank_acc": round(v["blank_ok"] / max(1, v["n"]), 4),
            "lift_pp": round(((v["real_ok"] - v["blank_ok"]) / max(1, v["n"])) * 100.0, 2),
            "flip_rate": round(v["flips"] / max(1, v["n"]), 4),
        }
        for bm, v in sorted(by_bench.items())
    }
    return rw_res


def _score_box_cases_http(
    cases: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path | None,
    url: str,
    model_name: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    preds: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    errors = 0

    for idx, c in enumerate(cases, 1):
        cid = str(c["case_id"])
        sp = Path(str(c["scene_path"]))
        if not sp.is_file() and base_dir is not None:
            sp = base_dir / str(c.get("scene_rel") or ("images/" + sp.name))
        ep = Path(str(c["exemplar_path"]))
        if not ep.is_file() and base_dir is not None:
            ep = base_dir / str(c.get("exemplar_rel") or ("images/" + ep.name))
        s_fmt, s_b64 = _file_b64(sp)
        e_fmt, e_b64 = _file_b64(ep)
        payload = {
            "model": model_name,
            "state": str(c.get("state") or "<scene_image>"),
            "assets": {
                "scene_image": {"type": "image", "format": s_fmt, "data_base64": s_b64},
                "ref_exemplar": {"type": "image", "format": e_fmt, "data_base64": e_b64},
            },
            "questions": {
                "loc": {
                    "type": "box",
                    "instructions": str(c.get("instructions") or "Locate the item matching <ref_exemplar> inside <scene_image>."),
                }
            },
        }
        status, resp, _, dt_ms = _post_systemone(url, payload, timeout=30.0)
        latencies.append(dt_ms)
        if status != 200 or not isinstance(resp, Mapping):
            errors += 1
            preds[cid] = {"box": [0.0, 0.0, 0.1, 0.1], "confidence": 0.0}
        else:
            ans = (resp.get("answers") or {}).get("loc") or {}
            bdict = ans.get("box") or {}
            if isinstance(bdict, Mapping):
                pbox = [float(bdict.get("top", 0.0)), float(bdict.get("left", 0.0)), float(bdict.get("bottom", 0.1)), float(bdict.get("right", 0.1))]
            elif isinstance(bdict, Sequence) and len(bdict) == 4:
                pbox = [float(x) for x in bdict]
            else:
                pbox = [0.0, 0.0, 0.1, 0.1]
            conf = float(ans.get("confidence", 0.0))
            preds[cid] = {"box": pbox, "confidence": conf}

        present = bool(c["present"])
        pbox = preds[cid]["box"]
        conf = float(preds[cid]["confidence"])
        iou = compute_box_iou(pbox, c["gt_box"]) if (present and c.get("gt_box")) else 0.0
        pt_in = point_in_box(pbox, c["gt_box"]) if (present and c.get("gt_box")) else False
        records.append(
            {
                "case_id": cid,
                "present": present,
                "difficulty": str(c.get("difficulty") or c.get("regime") or ("present" if present else "absent")),
                "iou": round(iou, 6),
                "point_in": bool(pt_in),
                "confidence": conf,
                "conf_logit": _logit_from_conf(conf),
                "mask_max": conf,
            }
        )
        if idx % 100 == 0 or idx == len(cases):
            print(f"[cert_v2_prod] box {idx}/{len(cases)} (errors={errors})", flush=True)

    return preds, records, summarize_box_eval_outputs(cases, preds, records, latencies, errors=errors)


def _http_box_post_with_danger_zone(url: str, payload: Mapping[str, Any], *, api_key: str | None = None, timeout: float = 30.0):
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
        "User-Agent": "TestForge-CertV2/1.0",
        "TypeSafe-Danger-Zone-Images": "true",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, json.loads(raw), {k.lower(): v for k, v in resp.headers.items()}, round(dt_ms, 2)


def run_cert_v2_prod_eval(
    *,
    cert_dir: Path,
    out_json: Path,
    out_md: Path,
    url: str = DEFAULT_PROD_ENDPOINT,
    model_name: str = "herb-omni-v3",
) -> dict[str, Any]:
    cert_dir = Path(cert_dir).expanduser()
    # Patch _post_systemone wrapper so Danger-Zone-Images header is sent for every box/vision request
    import verify_live_adapters_parity as vlp

    vlp_orig = vlp._post_systemone
    vlp._post_systemone = _http_box_post_with_danger_zone
    try:
        with tempfile.TemporaryDirectory() as tmpd:
            dev_dir = Path(tmpd) / "dev_cal_v2"
            dev_cases = [
                c.to_dict()
                for c in generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=20261209, split="dev_cal_v2")
            ]
            _, dev_recs, dev_meta = _score_box_cases_http(dev_cases, base_dir=dev_dir, url=url, model_name=model_name)

        real_dir = cert_dir / "real_box_cert_v2"
        real_cases = [json.loads(ln) for ln in (real_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        _, real_recs, real_meta = _score_box_cases_http(real_cases, base_dir=real_dir, url=url, model_name=model_name)
        real_dev_xfer = fit_dev_and_transfer_to_sealed(dev_recs, real_recs)

        proc_dir = cert_dir / "multi_image_box_cert_v2"
        proc_cases = [json.loads(ln) for ln in (proc_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        _, proc_recs, proc_meta = _score_box_cases_http(proc_cases, base_dir=proc_dir, url=url, model_name=model_name)
        proc_dev_xfer = fit_dev_and_transfer_to_sealed(dev_recs, proc_recs)

        comb_recs = real_recs + proc_recs
        comb_dev_xfer = fit_dev_and_transfer_to_sealed(dev_recs, comb_recs)
        k_comb_050 = sum(1 for r in comb_recs if not r["present"] and r["confidence"] >= 0.5)
        n_comb_neg = sum(1 for r in comb_recs if not r["present"])

        rw_dir = cert_dir / "realworld_multimodal_v2"
        rw_items = load_realworld_v2_as_ood_items(rw_dir / "manifest.jsonl")
        rw_scorer = make_http_scorer(url, model=model_name, post_fn=_http_box_post_with_danger_zone)
        rw_res = evaluate_realworld_demo(rw_items, rw_scorer, label=model_name)
    finally:
        vlp._post_systemone = vlp_orig

    summarize_realworld_v2_report(rw_res, cert_dir / "realworld_multimodal_v2" / "manifest.jsonl")

    report = {
        "schema_version": "cert_v2_prod_baseline_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": url,
        "model": model_name,
        "dev_cal_v2": dev_meta,
        "real_box_cert_v2": {**real_meta, "disjoint_dev_transfer": real_dev_xfer},
        "multi_image_box_cert_v2": {**proc_meta, "disjoint_dev_transfer": proc_dev_xfer},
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
    out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    out_md.expanduser().parent.mkdir(parents=True, exist_ok=True)
    out_json.expanduser().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rb = real_meta["raw_metrics"]
    pb = proc_meta["raw_metrics"]
    md = [
        f"# Cert Suite v2 Live Production Baseline (`{model_name}`)",
        "",
        f"- **Endpoint:** `{url}`",
        f"- **`real_box_cert_v2` (`{rb['n_present']}+{rb['n_absent']}`):** Raw Acc@50 `{rb['acc50']*100:.2f}%` (95% CI `[{real_meta['raw_acc50_ci95'][0]*100:.1f}%, {real_meta['raw_acc50_ci95'][1]*100:.1f}%]`), PointAcc `{rb['point_acc']*100:.2f}%`, mIoU `{rb['miou']:.4f}`, AUROC `{real_meta['auroc']:.4f}`, Absent FP@0.50 `{real_meta['absent_fp_050_k']}/{real_meta['absent_fp_050_n']}` (`CP95 UB={real_meta['absent_fp_050_cp95_upper']*100:.2f}%`)",
        f"  - Frozen Disjoint-Dev `tau_dev_0fp` on `real_box_cert_v2`: gated_acc50 `{real_dev_xfer['sealed_zero_leak_transfer']['tau_dev_0fp_frozen']['gated_acc50']*100:.2f}%`, absent_fp `{real_dev_xfer['sealed_zero_leak_transfer']['tau_dev_0fp_frozen']['absent_fp_rate']*100:.2f}%`",
        f"- **`multi_image_box_cert_v2` (`{pb['n_present']}+{pb['n_absent']}`):** Raw Acc@50 `{pb['acc50']*100:.2f}%`, PointAcc `{pb['point_acc']*100:.2f}%`, mIoU `{pb['miou']:.4f}`, AUROC `{proc_meta['auroc']:.4f}`, Absent FP@0.50 `{proc_meta['absent_fp_050_k']}/{proc_meta['absent_fp_050_n']}`",
        f"- **Combined Box (`{report['combined_box_cert_v2']['n_present']}+{n_comb_neg}`):** Absent FP@0.50 `{k_comb_050}/{n_comb_neg}` (`{report['combined_box_cert_v2']['absent_fp_050_rate']*100:.2f}%`, `CP95 UB={report['combined_box_cert_v2']['absent_fp_050_cp95_upper']*100:.2f}%`)",
        f"- **`realworld_multimodal_v2` (`{rw_res['n']}` paired):** Real `{rw_res['real_acc']*100:.2f}%` (95% CI `[{rw_res['real_acc_ci95'][0]*100:.1f}%, {rw_res['real_acc_ci95'][1]*100:.1f}%]`) vs Blank `{rw_res['blank_acc']*100:.2f}%` (Lift `{rw_res['real_minus_blank_lift_pp']:+.2f}pp`, Flip `{rw_res['flip_rate']*100:.1f}%`)",
        "",
        "| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bm, v in (rw_res.get("by_benchmark") or {}).items():
        md.append(
            f"| `{bm}` | {v['n']} | {v['real_acc']*100:.1f}% `[{v['real_acc_ci95'][0]*100:.1f},{v['real_acc_ci95'][1]*100:.1f}]` | {v['blank_acc']*100:.1f}% | {v['lift_pp']:+.1f}pp | {v['flip_rate']*100:.1f}% |"
        )
    out_md.expanduser().write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--url", type=str, default=DEFAULT_PROD_ENDPOINT)
    ap.add_argument("--model", type=str, default="herb-omni-v3")
    args = ap.parse_args()
    rep = run_cert_v2_prod_eval(
        cert_dir=args.cert_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        url=args.url,
        model_name=args.model,
    )
    print(Path(args.out_md).read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
