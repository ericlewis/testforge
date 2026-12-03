#!/usr/bin/env python3
"""Compile exact separated Cert Suite v2 operating-point curves (`$0.00/hr`).

Separates real scene grounding (`real_box_cert_v2`: 160+320) from procedural
multi-image grounding (`multi_image_box_cert_v2`: 200+200) and `dev_cal_v2`
(120+30) at independently dev-frozen thresholds under the exact same risk rule,
highlighting the precision-recall trade vs deployed `herb-omni-v3`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from diag_eg2_stage2_d import clopper_pearson_one_sided_upper  # noqa: E402

DEFAULT_PROD_PATH = Path("eval_harness/cert_suite_v2/cert_v2_prod_baseline_herb_omni_v3.json")
DEFAULT_ARM2_PATH = Path("eval_harness/cert_suite_v2/cert_v2_eg2_phase1_arm2_baseline.json")


def _extract_panel_geometry(panel_obj: Mapping[str, Any]) -> dict[str, Any]:
    raw = panel_obj["raw_metrics"]
    return {
        "n_present": int(raw["n_present"]),
        "n_absent": int(raw["n_absent"]),
        "raw_acc50_ungated": float(raw["acc50"]),
        "raw_acc50_ci95": list(panel_obj.get("raw_acc50_ci95", [])),
        "raw_acc75": float(raw.get("acc75", 0.0)),
        "raw_point_acc": float(raw.get("point_acc", 0.0)),
        "raw_miou": float(raw.get("miou", 0.0)),
        "auroc": float(panel_obj.get("auroc", 0.0)),
    }


def _extract_panel_curve(panel_obj: Mapping[str, Any], *, is_combined: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ta_default = (panel_obj.get("threshold_audit") or {}).get("before_default_p05")
    if not is_combined and isinstance(ta_default, Mapping):
        fp_cnt_str = str(ta_default["absent_fp_count"])
        k_fp, n_fp = (int(x) for x in fp_cnt_str.split("/"))
        rows.append(
            {
                "operating_point": "gated_p05_tau0",
                "threshold_logit": float(ta_default["threshold_logit"]),
                "threshold_prob": float(ta_default["threshold_prob"]),
                "raw_acc50": float(ta_default["raw_acc50"]),
                "gated_acc50": float(ta_default["gated_acc50"]),
                "pos_abstain_rate": float(ta_default["pos_abstain_rate"]),
                "absent_fp_k": k_fp,
                "absent_fp_n": n_fp,
                "absent_fp_count": fp_cnt_str,
                "absent_fp_rate": float(ta_default["absent_fp_rate"]),
                "absent_fp_cp95_upper": clopper_pearson_one_sided_upper(k_fp, max(1, n_fp), 0.05),
                "raw_miou": float(ta_default.get("raw_miou", 0.0)),
            }
        )
    xfer = panel_obj["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]
    for key in (
        "tau_dev_0fp_frozen",
        "tau_dev_1of30_frozen",
        "tau_dev_youden_frozen",
        "platt_p05_frozen",
    ):
        if key not in xfer:
            continue
        op = xfer[key]
        fp_cnt_str = str(op["absent_fp_count"])
        k_fp, n_fp = (int(x) for x in fp_cnt_str.split("/"))
        cp95 = float(op["absent_fp_cp95_upper"]) if "absent_fp_cp95_upper" in op else clopper_pearson_one_sided_upper(k_fp, max(1, n_fp), 0.05)
        rows.append(
            {
                "operating_point": key,
                "threshold_logit": float(op["threshold_logit"]),
                "threshold_prob": float(op["threshold_prob"]),
                "raw_acc50": float(op["raw_acc50"]),
                "gated_acc50": float(op["gated_acc50"]),
                "gated_acc50_ci95": list(op.get("gated_acc50_ci95", [])),
                "pos_abstain_rate": float(op["pos_abstain_rate"]),
                "absent_fp_k": k_fp,
                "absent_fp_n": n_fp,
                "absent_fp_count": fp_cnt_str,
                "absent_fp_rate": float(op["absent_fp_rate"]),
                "absent_fp_cp95_upper": cp95,
                "raw_miou": float(op.get("raw_miou", 0.0)),
            }
        )
    return rows


def _extract_dev_curve(dev_obj: Mapping[str, Any]) -> list[dict[str, Any]]:
    ta = dev_obj["threshold_audit"]
    rows: list[dict[str, Any]] = []
    for key in (
        "before_default_p05",
        "after_absent_fp_0pct",
        "after_absent_fp_1of30",
        "after_youden_j",
        "after_platt_p05",
    ):
        if key not in ta:
            continue
        op = ta[key]
        rows.append(
            {
                "operating_point": key,
                "threshold_logit": float(op["threshold_logit"]),
                "threshold_prob": float(op["threshold_prob"]),
                "raw_acc50": float(op["raw_acc50"]),
                "gated_acc50": float(op["gated_acc50"]),
                "pos_abstain_rate": float(op["pos_abstain_rate"]),
                "absent_fp_count": str(op["absent_fp_count"]),
                "absent_fp_rate": float(op["absent_fp_rate"]),
            }
        )
    return rows


def build_operating_point_report(prod_doc: Mapping[str, Any], arm2_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Build exact separated curve summary across `herb-omni-v3` and `eg2-phase1-arm2`."""
    models = {
        "herb_omni_v3": {
            "label": "Deployed `herb-omni-v3`",
            "dev_cal_v2_geometry": _extract_panel_geometry(prod_doc["dev_cal_v2"]),
            "real_box_cert_v2_geometry": _extract_panel_geometry(prod_doc["real_box_cert_v2"]),
            "multi_image_box_cert_v2_geometry": _extract_panel_geometry(prod_doc["multi_image_box_cert_v2"]),
            "dev_cal_v2": _extract_dev_curve(prod_doc["dev_cal_v2"]),
            "real_box_cert_v2": _extract_panel_curve(prod_doc["real_box_cert_v2"]),
            "multi_image_box_cert_v2": _extract_panel_curve(prod_doc["multi_image_box_cert_v2"]),
            "combined_box_cert_v2": _extract_panel_curve(prod_doc["combined_box_cert_v2"], is_combined=True),
        },
        "eg2_phase1_arm2": {
            "label": "EG2 Phase 1 Arm 2 (`full_unified`)",
            "dev_cal_v2_geometry": _extract_panel_geometry(arm2_doc["dev_cal_v2"]),
            "real_box_cert_v2_geometry": _extract_panel_geometry(arm2_doc["real_box_cert_v2"]),
            "multi_image_box_cert_v2_geometry": _extract_panel_geometry(arm2_doc["multi_image_box_cert_v2"]),
            "dev_cal_v2": _extract_dev_curve(arm2_doc["dev_cal_v2"]),
            "real_box_cert_v2": _extract_panel_curve(arm2_doc["real_box_cert_v2"]),
            "multi_image_box_cert_v2": _extract_panel_curve(arm2_doc["multi_image_box_cert_v2"]),
            "combined_box_cert_v2": _extract_panel_curve(arm2_doc["combined_box_cert_v2"], is_combined=True),
        },
    }
    return {
        "schema_version": "cert_v2_operating_point_curves_v1",
        "framing_note": (
            "Arm 2 vs herb-omni-v3 on Cert Suite v2 box grounding reflects a precision-recall "
            "operating-point trade (lower FP / higher abstention vs higher recall / higher FP), "
            "NOT an unconditional quality win; real_box_cert_v2 (160+320) and "
            "multi_image_box_cert_v2 (200+200) must always be inspected separately alongside "
            "untouched cert_suite_v2_confirm after Stage 2.1 selection."
        ),
        "panel_role": {
            "cert_suite_v2": "LOCKED_LONGITUDINAL_DIAGNOSTIC",
            "cert_suite_v2_confirm": "RESERVED_UNTOUCHED_CONFIRMATION_TRANCHE",
        },
        "models": models,
    }


def render_operating_point_markdown(rep: Mapping[str, Any]) -> str:
    """Render readable side-by-side separated Markdown operating-point curves."""
    lines = [
        "# HER-26 Cert Suite v2 — Separated Operating-Point Curves (`$0.00/hr`)",
        "",
        f"> **Operating-Point Framing:** {rep['framing_note']}",
        "",
        "## Ungated Localization Geometry & Rank Separability (No Confidence Gate)",
        "| Panel | Model | Raw Acc@50 (Ungated) | Raw Acc@75 | Point Acc | mIoU | Presence AUROC |",
        "|---|---|---|---|---|---|---|",
    ]
    prod = rep["models"]["herb_omni_v3"]
    arm2 = rep["models"]["eg2_phase1_arm2"]
    for gk, glbl in (
        ("real_box_cert_v2_geometry", "`real_box_cert_v2` (160+320)"),
        ("multi_image_box_cert_v2_geometry", "`multi_image_box_cert_v2` (200+200)"),
        ("dev_cal_v2_geometry", "`dev_cal_v2` (120+30)"),
    ):
        for mname, mobj in (("`herb-omni-v3`", prod), ("`eg2-arm2`", arm2)):
            g = mobj[gk]
            lines.append(
                f"| {glbl} | {mname} | **{g['raw_acc50_ungated']*100:.2f}%** | {g['raw_acc75']*100:.2f}% | "
                f"{g['raw_point_acc']*100:.2f}% | {g['raw_miou']:.4f} | **{g['auroc']:.5f}** |"
            )
    lines.append("")
    for panel, title in (
        ("real_box_cert_v2", "Thresholded Curve: Real RefCOCOplus (`real_box_cert_v2`, 160 present + 320 unique absent)"),
        ("multi_image_box_cert_v2", "Thresholded Curve: Procedural Multi-Image (`multi_image_box_cert_v2`, 200 present + 200 unique absent)"),
        ("combined_box_cert_v2", "Thresholded Curve: Combined Box Cert v2 (360 present + 520 absent)"),
        ("dev_cal_v2", "Thresholded Curve: Dev Calibration (`dev_cal_v2`, 120 present + 30 absent — threshold selection set)"),
    ):
        lines.extend(
            [
                f"## {title}",
                "| Model | Operating Point | Logit Thresh | Gated Acc@50 | Pos Abstain | Absent FP (`k/N`) | Absent FP Rate | CP 95% Upper |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for mname, mobj in (("`herb-omni-v3`", prod), ("`eg2-arm2`", arm2)):
            for r in mobj[panel]:
                cp95 = f"{r['absent_fp_cp95_upper']*100:.2f}%" if "absent_fp_cp95_upper" in r else "dev"
                lines.append(
                    f"| {mname} | `{r['operating_point']}` | `{r['threshold_logit']:+.4f}` | "
                    f"**{r['gated_acc50']*100:.2f}%** | {r['pos_abstain_rate']*100:.2f}% | "
                    f"`{r['absent_fp_count']}` | {r['absent_fp_rate']*100:.2f}% | {cp95} |"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize separated Cert v2 operating-point curves.")
    ap.add_argument("--prod-json", type=Path, default=DEFAULT_PROD_PATH)
    ap.add_argument("--arm2-json", type=Path, default=DEFAULT_ARM2_PATH)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = build_operating_point_report(
        json.loads(args.prod_json.read_text(encoding="utf-8")),
        json.loads(args.arm2_json.read_text(encoding="utf-8")),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_operating_point_markdown(rep), encoding="utf-8")
    print(f"[summarize_cert_v2_operating_points] wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
