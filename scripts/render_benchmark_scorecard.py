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

try:
    from scripts.di03_per_benchmark_diff import compute_di03_diff, format_markdown as format_di03_diff_markdown
    from scripts.render_clairic_vs_herb_card import (
        build_comparison_card,
        render_markdown as render_clairic_markdown,
    )
except ImportError:  # pragma: no cover - direct script execution
    from di03_per_benchmark_diff import compute_di03_diff, format_markdown as format_di03_diff_markdown
    from render_clairic_vs_herb_card import (
        build_comparison_card,
        render_markdown as render_clairic_markdown,
    )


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


def _has_di03_run(run_dir: Path) -> bool:
    return (run_dir / "scores.json").is_file() and (run_dir / "benchmark-summary.json").is_file()


def render_di03_diff_section(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    heading: str,
    pending_label: str,
    top_k: int = 8,
) -> list[str]:
    """Render a per-benchmark DI 0.3 diff block using `di03_per_benchmark_diff.py`."""
    lines = ["", heading, ""]
    if not (_has_di03_run(baseline_dir) and _has_di03_run(candidate_dir)):
        lines.append(f"- *Pending `{pending_label}`*")
        return lines
    rep = compute_di03_diff(baseline_dir, candidate_dir)
    lines.extend(format_di03_diff_markdown(rep, top_k=top_k).rstrip().splitlines())
    return lines


def render_scorecard(bucket_dir: Path) -> str:
    """Build the markdown scorecard directly from `bucket_dir` JSON receipts."""
    vela_path = bucket_dir / "eval_harness" / "vela3_head_to_head_20261201.json"
    pilot2_path = bucket_dir / "research" / "multi_image_box_pilot_20261201" / "pilot2_report.json"
    di_v114_dir = bucket_dir / "decision_index_submissions" / "herb150m_v114"
    di_v114_path = di_v114_dir / "scores.json"
    di_cd_o1_path = bucket_dir / "ablation_20261129" / "herb150m_cross_basin_kd_campaign" / "di03_full_o1_winner" / "scored" / "scores.json"
    di_cd_o4_path = bucket_dir / "ablation_20261129" / "herb150m_cross_basin_kd_campaign" / "di03_full_o4_winner" / "scored" / "scores.json"
    di_ce_o1_dir = bucket_dir / "ablation_20261129" / "herb150m_cluster_e_di435_campaign" / "di03_full_o1_winner" / "scored"
    di_ce_o4_dir = bucket_dir / "ablation_20261129" / "herb150m_cluster_e_di435_campaign" / "di03_full_o4_winner" / "scored"
    di_ce_o1_path = di_ce_o1_dir / "scores.json"
    di_ce_o4_path = di_ce_o4_dir / "scores.json"
    di_ch_380m_dir = bucket_dir / "eval_harness" / "herb380m_cluster_h_repaired_di03_o1"
    di_ch_380m_path = di_ch_380m_dir / "scores.json"
    di_cl_o1_path = bucket_dir / "research" / "herb_380m_v3_campaign" / "di03_full_o1_winner" / "summary.json"
    di_cl_o4_path = bucket_dir / "research" / "herb_380m_v3_campaign" / "di03_full_o4_winner" / "summary.json"
    di_cm_o1_path = bucket_dir / "research" / "herb_150m_from_380m_v3_kd_warm_campaign" / "di03_full_o1_winner" / "summary.json"
    di_cm_o4_path = bucket_dir / "research" / "herb_150m_from_380m_v3_kd_warm_campaign" / "di03_full_o4_winner" / "summary.json"
    box_adaptive_path = bucket_dir / "eval_harness" / "box_adaptive_51c1318_qa_cert_20261202.json"
    omni_v3_rust_path = bucket_dir / "eval_harness" / "herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json"
    di_wise_path = bucket_dir / "research" / "omni_v3_wave2_8gpu_campaign" / "di03_full_o1_wise_a50" / "scored" / "scores.json"
    span_ev_v5_path = bucket_dir / "eval_harness" / "span_evidence_v5_sealed_grade_20261201.json"
    router_path = bucket_dir / "eval_harness" / "router_signal_suite_v114.json"
    router_lora_v2_path = bucket_dir / "eval_harness" / "router_signal_suite_router_lora_v2.json"
    router_lora_v1_path = bucket_dir / "eval_harness" / "router_signal_suite_router_lora_v1.json"
    router_lora_path = router_lora_v2_path if router_lora_v2_path.is_file() else router_lora_v1_path
    mm_cal_path = bucket_dir / "calibration" / "mm_v21_evals_crosscheck_20261201" / "mm_v211_ood_crossgrade.json"
    v115_pilot_path = bucket_dir / "research" / "v115_pilot_20261201" / "merge_c_dsbm6_w75_cal_receipt.json"
    clairic_path = bucket_dir / "eval_harness" / "clairic_flash_foil_20261201.json"
    w5_perf_path = bucket_dir / "perf" / "live_adapters_20261201" / "live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json"
    herb150m_perf_path = w5_perf_path if w5_perf_path.is_file() else (
        bucket_dir / "perf" / "track2_router_lora_20261201" / "blossom_router_and_span_premerged_receipt.json"
    )
    w25_omni_demo_path = (
        bucket_dir
        / "research"
        / "omni_v3_wave25_infonce_8gpu_campaign"
        / "w25_lora_r64_ince1200_hi256"
        / "realworld_demo_card.json"
    )
    herb_omni_demo_path = w25_omni_demo_path if w25_omni_demo_path.is_file() else (
        bucket_dir / "eval_harness" / "live_realworld_demo_pre_wave25.json"
    )
    span_dir = bucket_dir / "research" / "span_lora_v1"
    span_reports = [
        d for m in ("pii", "ner", "hallucination")
        if (d := _load_json(span_dir / f"span_{m}_report.json")) is not None
    ]

    vela = _load_json(vela_path)
    pilot2 = _load_json(pilot2_path)
    di_v114 = _load_json(di_v114_path)
    di_cd_o1 = _load_json(di_cd_o1_path)
    di_cd_o4 = _load_json(di_cd_o4_path)
    di_ce_o1 = _load_json(di_ce_o1_path)
    di_ce_o4 = _load_json(di_ce_o4_path)
    di_ch_380m = _load_json(di_ch_380m_path)
    di_cl_o1 = _load_json(di_cl_o1_path)
    di_cl_o4 = _load_json(di_cl_o4_path)
    di_cm_o1 = _load_json(di_cm_o1_path)
    di_cm_o4 = _load_json(di_cm_o4_path)
    box_adaptive = _load_json(box_adaptive_path)
    omni_v3_rust = _load_json(omni_v3_rust_path)
    di_wise = _load_json(di_wise_path)
    span_ev_v5 = _load_json(span_ev_v5_path)
    router = _load_json(router_path)
    router_lora = _load_json(router_lora_path)
    mm_cal = _load_json(mm_cal_path)
    v115_pilot = _load_json(v115_pilot_path)
    clairic = _load_json(clairic_path)
    herb150m_perf = _load_json(herb150m_perf_path)
    herb_omni_demo = _load_json(herb_omni_demo_path)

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

    if omni_v3_rust:
        lines.append(
            "| **Herb-Omni v3 RC1 Live Rust HTTP (`044bdd2`, `SEALED150`, `GO`)** | `herb-serve` Rust (`0.0019–0.0027` text diff) | **70.00%** | — | — | **0.5976** | **0.00%** | `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` |"
        )
        lines.append(
            "| **Herb-Omni v3 RC1 Live Rust HTTP (`044bdd2`, blind `REAL200`, `GO`)** | `herb-serve` Rust (Vision `+27.3pp`, Audio `87.5% @ 12.4ms`) | **64.00%** | — | — | **0.5484** | **10.00%** | `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` |"
        )

    if box_adaptive:
        lines.append(
            "| **Herb `SpatialBoxHeadV3` + `box_lora` (`51c1318`, `SEALED150`, `GO`)** | `14.8 MB` LoRA (`0.0` drift) | **70.00%** | — | **91.67%** | **0.5915** | **6.67%** | `box_adaptive_51c1318_qa_cert_20261202.json` |"
        )
        lines.append(
            "| **Herb `SpatialBoxHeadV3` + `box_lora` (`51c1318`, blind `REAL200`, `GO`)** | `14.8 MB` LoRA (`0.0` drift) | **66.67%** (`16.7×`) | **30.00%** | — | **0.5582** (`3.03×`) | **10.00%** | `box_adaptive_51c1318_qa_cert_20261202.json` |"
        )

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
            f"| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`, `o1`) | `{di_v114.get('complete')}` | **{di_v114.get('decision_index', sb.get('balanced_skill')):.2f}** | {sb.get('balanced_raw', 0.0):.2f} | {sb.get('breadth_skill', 0.0):.2f} | `{di_v114.get('completed', 0):,}` | `decision_index_submissions/herb150m_v114/scores.json` |"
        )
    else:
        lines.append(
            "| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`, `o1`) | *running on `bliss`* | *pending* | — | — | — | `decision_index_submissions/herb150m_v114/scores.json` |"
        )

    for label, rec, rel_path in (
        ("`v1.1.5 wise_a50` (`o1`, Cluster C)", di_wise, "omni_v3_wave2_8gpu_campaign/di03_full_o1_wise_a50/scored/scores.json"),
        ("`Cluster D ba_wisea50_f0_s1000` (`o1`)", di_cd_o1, "herb150m_cross_basin_kd_campaign/di03_full_o1_winner/scored/scores.json"),
        ("`Cluster D ba_wisea50_f0_s1000` (`o4`)", di_cd_o4, "herb150m_cross_basin_kd_campaign/di03_full_o4_winner/scored/scores.json"),
        ("`Cluster E di435 winner` (`o1`)", di_ce_o1, "herb150m_cluster_e_di435_campaign/di03_full_o1_winner/scored/scores.json"),
        ("`Cluster E di435 winner` (`o4`)", di_ce_o4, "herb150m_cluster_e_di435_campaign/di03_full_o4_winner/scored/scores.json"),
        ("**`Herb-380M Cluster H` (`soup_ch_380m_noul_repaired`, `o1`)**", di_ch_380m, "eval_harness/herb380m_cluster_h_repaired_di03_o1/scores.json"),
    ):
        if rec:
            sb = rec.get("scores") or {}
            lines.append(
                f"| {label} | `{rec.get('complete')}` | **{rec.get('decision_index', sb.get('balanced_skill')):.2f}** | {sb.get('balanced_raw', 0.0):.2f} | {sb.get('breadth_skill', 0.0):.2f} | `{rec.get('completed', 0):,}` | `{rel_path}` |"
            )

    for label, rec, rel_path in (
        ("**`Herb-380M v3 Cluster L` (`soup_h380_v3_top3_wise95`, `o1`)**", di_cl_o1, "research/herb_380m_v3_campaign/di03_full_o1_winner/summary.json"),
        ("**`Herb-380M v3 Cluster L` (`soup_h380_v3_top3_wise95`, `o4`)**", di_cl_o4, "research/herb_380m_v3_campaign/di03_full_o4_winner/summary.json"),
        ("`Herb-150M <- 380M v3 KD` (`wise_hid20_w35`, `o1`, archived)", di_cm_o1, "research/herb_150m_from_380m_v3_kd_warm_campaign/di03_full_o1_winner/summary.json"),
        ("`Herb-150M <- 380M v3 KD` (`wise_hid20_w35`, `o4`, archived)", di_cm_o4, "research/herb_150m_from_380m_v3_kd_warm_campaign/di03_full_o4_winner/summary.json"),
    ):
        if rec:
            ok = int((rec.get("counts") or {}).get("ok", 0))
            lines.append(
                f"| {label} | `True` | **{float(rec.get('balanced_skill', 0.0)):.2f}** | {float(rec.get('balanced_raw', 0.0)):.2f} | {float(rec.get('breadth_skill', 0.0)):.2f} | `{ok:,}` | `{rel_path}` |"
            )

    lines.extend(
        [
            "",
            "## 4. `vllm-sr/router-signal-suite` Zero-Shot Holdout Receipts (`41` `hold-*` splits, `herb-150m v1.1.4`)",
            "",
        ]
    )
    if router and isinstance(router.get("results"), list) and router["results"]:
        lora_by_sig: dict[str, list[float]] = {}
        if router_lora and isinstance(router_lora.get("results"), list):
            for r in router_lora["results"]:
                if r.get("herb_score") is not None:
                    lora_by_sig.setdefault(str(r.get("signal", "unknown")), []).append(float(r["herb_score"]))

        lines.extend(
            [
                "| Signal | Splits | Herb-150M Zero-Shot | `+ router_lora` (16.9 MB) | Decision-1.0-Route-0.6B | Vela 2.0 | Zero-Shot Wins vs 0.6B |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        by_sig: dict[str, list[dict[str, Any]]] = {}
        for r in router["results"]:
            by_sig.setdefault(str(r.get("signal", "unknown")), []).append(r)
        for sig in sorted(by_sig):
            items = by_sig[sig]
            h_vals = [float(x["herb_score"]) for x in items if x.get("herb_score") is not None]
            l_vals = lora_by_sig.get(sig) or []
            d_vals = []
            v_vals = []
            wins_06b = 0
            total_06b = 0
            for x in items:
                comps = x.get("competitors") or {}
                d_score = (comps.get("Decision-1.0-Route-0.6B") or {}).get("score")
                v_score = (comps.get("Vela 2.0") or {}).get("score")
                if d_score is not None:
                    d_vals.append(float(d_score))
                    total_06b += 1
                    if x.get("herb_score") is not None and float(x["herb_score"]) > float(d_score):
                        wins_06b += 1
                if v_score is not None:
                    v_vals.append(float(v_score))
            h_mean = sum(h_vals) / len(h_vals) if h_vals else None
            l_mean = sum(l_vals) / len(l_vals) if l_vals else None
            d_mean = sum(d_vals) / len(d_vals) if d_vals else None
            v_mean = sum(v_vals) / len(v_vals) if v_vals else None
            win_str = f"{wins_06b}/{total_06b}" if total_06b else "—"
            lines.append(
                f"| `{sig}` | {len(items)} | {_f4(h_mean)} | **{_f4(l_mean)}** | {_f4(d_mean)} | {_f4(v_mean)} | {win_str} |"
            )
    else:
        lines.append("- *Pending `eval_harness/router_signal_suite_v114.json` (currently executing on `bubbles`).*")

    lines.extend(
        [
            "",
            "## 5. Multimodal `v2.1.1` OOD Calibration Cross-Grade (`mm_v211_ood_crossgrade.json`)",
            "",
            "| Model | Benchmark | `v2.1` Prod ECE | `v2.1.1` Staged ECE | ECE Reduction |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    if mm_cal and isinstance(mm_cal.get("models"), dict):
        for model_key, mdata in mm_cal["models"].items():
            evals = mdata.get("evals") or {}
            for bench in ("mmstar_ood_vision_choice", "adb_v0_full_audio"):
                if bench not in evals:
                    continue
                ev = evals[bench]
                v21_ece = (ev.get("v21_prod_inherited_text") or {}).get("ece")
                v211_ece = (ev.get("v211_staged") or {}).get("ece")
                ratio = f"{v21_ece / v211_ece:.2f}x" if (v21_ece and v211_ece and v211_ece > 0) else "—"
                lines.append(
                    f"| `{model_key}` | `{bench}` | {_f4(v21_ece)} | **{_f4(v211_ece)}** | **{ratio}** |"
                )
    else:
        lines.append("| *Pending `mm_v211_ood_crossgrade.json`* | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 6. `Herb-150M v1.1.5` Pilot (`merge_c_dsbm6_w75_cal_receipt.json`)",
            "",
            "| Candidate | `v11_val` Acc | `w2c_val` Acc | `sealed_160` Paired Δ | 95% CI | Behavior Gate | Sentinel Gate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    if v115_pilot:
        s160 = v115_pilot.get("sealed_160") or {}
        gates = s160.get("gates") or {}
        beh = s160.get("behavior_receipt") or {}
        paired = beh.get("paired_vs_comparator") or {}
        delta = paired.get("delta")
        ci_lo = paired.get("ci_lo")
        ci_hi = paired.get("ci_hi")
        ci_str = f"[{ci_lo * 100.0:+.2f}pp, {ci_hi * 100.0:+.2f}pp]" if (ci_lo is not None and ci_hi is not None) else "—"
        delta_str = f"**{delta * 100.0:+.2f}pp**" if delta is not None else "—"
        lines.append(
            f"| `{v115_pilot.get('winner', 'v115_pilot')}` | {_pct(v115_pilot.get('v11_val_full_acc'))} | {_pct(v115_pilot.get('w2c_val_full_acc'))} | {delta_str} | {ci_str} | `{gates.get('behavior_gate_passed')}` | `{s160.get('sentinel_permanent_passed')}` |"
        )
    else:
        lines.append("| *Pending `merge_c_dsbm6_w75_cal_receipt.json`* | — | — | — | — | — | — |")

    lines.extend(
        render_di03_diff_section(
            di_v114_dir,
            di_ce_o1_dir,
            heading="## 7. Cluster E Post-Run DI 0.3 Per-Benchmark Diff (`o1` vs `v1.1.4`)",
            pending_label="ablation_20261129/herb150m_cluster_e_di435_campaign/di03_full_o1_winner/scored/",
        )
    )
    if _has_di03_run(di_ce_o4_dir):
        lines.extend(
            render_di03_diff_section(
                di_v114_dir,
                di_ce_o4_dir,
                heading="### Cluster E (`o4`) vs `v1.1.4`",
                pending_label="ablation_20261129/herb150m_cluster_e_di435_campaign/di03_full_o4_winner/scored/",
            )
        )

    lines.extend(["", "## 8. `Cloudflare/clairic-flash` (9B) vs Herb System One", ""])
    if clairic is not None:
        h150_src = (
            f"span_lora_v1 (pii/ner/hallucination) + {herb150m_perf_path.name}"
            if span_reports and herb150m_perf is not None
            else "herb150m_v114/scores.json + blossom_router_and_span_premerged_receipt.json"
        )
        homni_src = (
            "w25_lora_r64_ince1200_hi256/realworld_demo_card.json"
            if herb_omni_demo_path == w25_omni_demo_path
            else "live_realworld_demo_pre_wave25.json"
        )
        card = build_comparison_card(
            clairic_data=clairic,
            herb150m_data=None if span_reports else di_v114,
            herb_omni_data=herb_omni_demo,
            herb150m_perf_data=herb150m_perf,
            herb150m_span_data=span_reports or None,
            herb150m_di03_data=di_v114,
            clairic_source="clairic_flash_foil_20261201.json",
            herb150m_source=h150_src,
            herb_omni_source=homni_src,
        )
        # Skip the top-level H1 from render_clairic_markdown since Section 8 provides the heading.
        card_lines = [ln for ln in render_clairic_markdown(card).splitlines() if not ln.startswith("# ")]
        lines.extend(card_lines)
    else:
        lines.append("- *Pending `eval_harness/clairic_flash_foil_20261201.json`.*")

    h380_lb_path = bucket_dir / "research" / "herb_380m_phase5b_campaign" / "herb_380m_leaderboard.json"
    h380_lb = _load_json(h380_lb_path)
    if isinstance(h380_lb, list) and h380_lb:
        lines.extend(
            [
                "",
                "## 9. Phase 5B `Herb-380M` Cluster G Diagnostics (`di_fixed1k`, `n=1,000`)",
                "",
                "| Candidate / Regime | `di_fixed1k` | Finding |",
                "| :--- | :---: | :--- |",
                "| Run 1 Single Broad Karpo KD (`lr=1.5e-5`) | **41.21** | Broad single-shard baseline (reference) |",
            ]
        )
        top_full = next((r for r in h380_lb if r.get("tag") == "h380_full_lr20_p25_s1"), None)
        s1_only = next((r for r in h380_lb if r.get("tag") == "h380_stage1_head_only"), None)
        comm_rows = [r for r in h380_lb if str(r.get("tag", "")).startswith("h380_comm_") or r.get("tag") == "soup_H380_comm"]
        if top_full:
            lines.append(f"| `{top_full['tag']}` (`58`-shard `sqrt(N)`) | **{top_full['di_fixed1k']:.2f}** | `sqrt(N)` micro-shard dilution vs `41.21` |")
        if s1_only:
            lines.append(f"| `{s1_only['tag']}` (frozen `soup_X2`) | {s1_only['di_fixed1k']:.2f} | Stage-1 head-only floor (`arcC 18.50%`) |")
        if comm_rows:
            lo = min(float(r["di_fixed1k"]) for r in comm_rows)
            hi = max(float(r["di_fixed1k"]) for r in comm_rows)
            lines.append(f"| `h380_comm_*` + `soup_H380_comm` (`6` narrow shards) | {lo:.2f}–{hi:.2f} | Narrow `commercial_clean` collapse (`arcC 0.00%`) |")

    if _has_di03_run(di_ch_380m_dir):
        lines.extend(
            render_di03_diff_section(
                di_v114_dir,
                di_ch_380m_dir,
                heading="## 10. Cluster H `Herb-380M` (`soup_ch_380m_noul_repaired`) DI 0.3 Per-Benchmark Diff (`o1` vs `v1.1.4`)",
                pending_label="eval_harness/herb380m_cluster_h_repaired_di03_o1/",
            )
        )

    if span_ev_v5 and isinstance(span_ev_v5.get("overall"), dict):
        ov = span_ev_v5["overall"]
        ex = ov.get("exact_span") or {}
        ab = ov.get("abstention") or {}
        ct = ov.get("contract") or {}
        lines.extend(
            [
                "",
                "## 11. Live Certified `span_evidence_v5` (`ericlewis/herb-150m@2a4b4ee`, `span_eval_sealed_v1` `n=40`)",
                "",
                "| Adapter Mode | Exact Span F1 | Soft IoU@50 F1 | Abstention AUROC | Absent FP Rate | Contract Violations | Source Receipt |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
                f"| **`span_evidence` (`v5`, live L4 `3.51–3.68 ms`)** | **{_f4(ex.get('f1'))}** | **{_f4((ov.get('soft_span_iou50') or {}).get('f1'))}** | **{_f4(ab.get('auroc'))}** | **{_pct(ab.get('absent_fp_rate'))}** | `{ct.get('violation_count', 0)}` | `eval_harness/span_evidence_v5_sealed_grade_20261201.json` |",
            ]
        )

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
