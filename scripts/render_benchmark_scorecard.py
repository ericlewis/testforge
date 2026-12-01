#!/usr/bin/env python3
"""Render a reproducible, zero-hand-edit executive benchmark scorecard from live JSON receipts.

Reads verified receipts under `--bucket-dir` (default: `~/bucket`) and writes
`docs/EXTERNAL_BENCHMARK_SCORECARD.md` (or `--out`). Missing optional receipts are
rendered cleanly as *pending* so the script stays runnable as new evals land.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _f4(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.4f}"


def render_scorecard(bucket_dir: Path) -> str:
    """Build the markdown scorecard directly from `bucket_dir` JSON receipts."""
    vela_path = bucket_dir / "eval_harness" / "vela3_head_to_head_20261201.json"
    pilot2_path = bucket_dir / "research" / "multi_image_box_pilot_20261201" / "pilot2_report.json"
    di_v114_path = bucket_dir / "decision_index_submissions" / "herb150m_v114" / "scores.json"
    router_path = bucket_dir / "eval_harness" / "router_signal_suite_v114.json"

    vela = _load_json(vela_path)
    pilot2 = _load_json(pilot2_path)
    di_v114 = _load_json(di_v114_path)
    router = _load_json(router_path)

    lines: list[str] = [
        "# External Benchmark Scorecard (Auto-Rendered)",
        "",
        "> **Reproducible Artifact:** Generated automatically by `scripts/render_benchmark_scorecard.py` directly from verified `~/bucket/` JSON receipts. Do not hand-edit.",
        "",
        "## 1. Multi-Image Cross-Reference `box` (`multi_image_box_sealed_v1`, 150 pairs)",
        "",
        "| Model / Variant | Params / Size | Acc@50 | Acc@75 | PointAcc | mIoU | Absent FP (30 absent) | Source Receipt |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    if pilot2:
        zs = (pilot2.get("experiment_1_zeroshot") or {}).get("zs_a_prod_single") or {}
        v25_rust = (pilot2.get("experiment_2_v25_pilot") or {}).get("v25_cross_ref_rust_spec") or {}
        v25_full = (pilot2.get("experiment_2_v25_pilot") or {}).get("v25_full_adapter") or {}
        lines.append(
            f"| **Herb `SpatialBoxHead v2.5` (Rust-spec)** | `117K` (`459 KB`) | **{_pct(v25_rust.get('acc50'))}** | **{_pct(v25_rust.get('acc75'))}** | **{_pct(v25_rust.get('point_acc'))}** | **{_f4(v25_rust.get('miou'))}** | {_pct(v25_rust.get('absent_fp_rate'))} | `pilot2_report.json` |"
        )
        lines.append(
            f"| Herb `SpatialBoxHead v2.5` (full adapter) | adapter | {_pct(v25_full.get('acc50'))} | {_pct(v25_full.get('acc75'))} | {_pct(v25_full.get('point_acc'))} | {_f4(v25_full.get('miou'))} | {_pct(v25_full.get('absent_fp_rate'))} | `pilot2_report.json` |"
        )
        lines.append(
            f"| Herb-Omni v2.1 prod baseline (`zs_a_prod_single`) | `343.4M` | {_pct(zs.get('acc50'))} | {_pct(zs.get('acc75'))} | {_pct(zs.get('point_acc'))} | {_f4(zs.get('miou'))} | {_pct(zs.get('absent_fp_rate'))} | `pilot2_report.json` |"
        )
    else:
        lines.append("| *Pending `pilot2_report.json`* | — | — | — | — | — | — | `missing` |")

    if vela and isinstance(vela.get("vela3_fast_vision"), dict):
        vv = vela["vela3_fast_vision"].get("multi_image_box_sealed_v1") or {}
        lines.append(
            f"| `vllm-sr/vela3-fast-vision` (competitor) | `1.48B` (`5.72 GB`) | {_pct(vv.get('acc50'))} | — | {_pct(vv.get('point_acc'))} | {_f4(vv.get('miou'))} | {_pct(vv.get('absent_fp_rate'))} | `vela3_head_to_head_20261201.json` |"
        )

    lines.extend(
        [
            "",
            "## 2. Text Decision Head-to-Head (`entity_other_v1` `n=502` & `H2a seed=9115` `n=1,200`)",
            "",
            "| Model | Params | `entity_other_v1` Overall | `invoice_matching` | `repair_triage` | `other_sink` | `H2a seed=9115` Macro | Source Receipt |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    if vela and isinstance(vela.get("vela3_fast_380m"), dict):
        v3 = vela["vela3_fast_380m"]
        ov = (v3.get("entity_other_v1_overall") or {}).get("accuracy")
        wf = v3.get("entity_other_v1_by_workflow") or {}
        inv = (wf.get("invoice_matching") or {}).get("accuracy")
        rep = (wf.get("repair_triage") or {}).get("accuracy")
        oth = (wf.get("other_sink_demo01_sealed") or {}).get("accuracy")
        h2a = v3.get("h2a_seed9115_macro_acc")
        lines.append(
            f"| `vllm-sr/vela3-fast` (competitor) | `380M` | {_pct(ov)} | {_pct(inv)} | {_pct(rep)} | {_pct(oth)} | {_pct(h2a)} | `vela3_head_to_head_20261201.json` |"
        )
    else:
        lines.append("| *Pending `vela3_head_to_head_20261201.json`* | — | — | — | — | — | — | `missing` |")

    lines.extend(
        [
            "",
            "## 3. Official Decision Index 0.3 Kit Receipts (`apolinario/decision-index`)",
            "",
            "| Model / Revision | Complete | Public DI 0.3 | Raw | Breadth | Completed Rows | Source Receipt |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    if di_v114:
        sb = di_v114.get("scores") or {}
        lines.append(
            f"| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`) | `{di_v114.get('complete')}` | **{di_v114.get('decision_index', sb.get('balanced_skill')):.2f}** | {sb.get('balanced_raw', 0.0):.2f} | {sb.get('breadth_skill', 0.0):.2f} | `{di_v114.get('completed', 0):,}` | `decision_index_submissions/herb150m_v114/scores.json` |"
        )
    else:
        lines.append(
            "| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`) | *running on `bliss`* | *pending* | — | — | — | `decision_index_submissions/herb150m_v114/scores.json` |"
        )

    lines.extend(
        [
            "",
            "## 4. `vllm-sr/router-signal-suite` Zero-Shot Holdout Receipts",
            "",
        ]
    )
    if router:
        lines.append(f"- Loaded `router_signal_suite_v114.json` (`{len(router)}` top-level keys).")
    else:
        lines.append("- *Pending `eval_harness/router_signal_suite_v114.json` (currently executing on `bubbles`).*")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket-dir", type=Path, default=Path.home() / "bucket")
    p.add_argument("--out", type=Path, default=Path("docs/EXTERNAL_BENCHMARK_SCORECARD.md"))
    args = p.parse_args(argv)

    md = render_scorecard(args.bucket_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out} ({len(md)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
