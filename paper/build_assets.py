#!/usr/bin/env python3
"""Generate publication-ready LaTeX tables, synced macros, and PDF/PNG figures from verified runs/ receipts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
RUNS_DIR = PAPER_DIR.parent / "runs"
GEN_DIR = PAPER_DIR / "generated"
FIG_DIR = PAPER_DIR / "figures"

# Published external comparator values from TestForge benchmark receipts / README.
AMBER_150M = {
    "label": r"\textit{Amber 150M (prior 150M SOTA)}",
    "orders": "---",
    "di": 42.75,
    "raw": None,
    "breadth": None,
    "knowledge": 13.75,
    "language": 43.47,
    "retrieval": 64.96,
    "tools": 61.29,
    "arts": 37.53,
    "med": None,
    "p95": None,
}

# Representative best Herb-150M progression milestones across waves (full DI 0.3 runs, --orders 1).
PROGRESSION_RUNS = [
    ("W4", "2026-11-20", "Multi-task CE+KD", "rtx6000_v4_full_di03_20261120/v4_3_full_s42"),
    ("W6a", "2026-11-20", "+HybridSetAttnHead", "rtx6000_v6a_full_di03_20261120/v6a_sab_v4_s42_s2"),
    ("W6b", "2026-11-20", "380M teacher soup", "rtx6000_v6b_full_di03_20261120/v6b_150m_sab_kd_soup"),
    ("W7", "2026-11-21", "Warm KD init", "rtx6000_v7_full_di03_20261121/v7_150m_warm_kd_soup"),
    ("W8", "2026-11-21", "Tool/API rebalance", "rtx6000_v8_full_di03_20261121/v8_150m_warm_kd_s1_soup"),
    ("W9", "2026-11-22", "Temp-KL distill", "rtx6000_v9_full_di03_20261122/v9_150m_fresh_tempkl_s1s2_soup"),
    ("W10", "2026-11-22", "150M/380M anchor", "rtx6000_v10_full_di03_20261122/v10_150m_anchor_7525"),
    ("W11", "2026-11-22", "Balanced stage mix", "rtx6000_v11_wave11_20261122/full_di03/v11_150m_gx_a60_q1_o1"),
    ("W14", "2026-11-23", "Qwen3 gated KD", "rtx6000_v14_qwen3_kd_20261123/full_di03/v14_soup_3way_eq_q1_o1"),
    ("W16", "2026-11-24", "Karpo-31B KD", "rtx6000_v16_karpo_kd_20261124/full_di03/v16_pa_wm_5050_q1_o1"),
    ("W18", "2026-11-24", "Embed-150M basin", "rtx6000_v18_karpo_kd_20261124/full_di03/v18_emb_s2_v17_8020_q1_o1"),
    ("W19", "2026-11-24", "Aux-gold + Karpo", "rtx6000_v19_karpo_kd_20261124/full_di03/v19_emb_aux_v18_7525_q1_o1"),
    ("AsymSoup", "2026-11-24", "Asym enc/head soup", "rtx6000_v27_karpo_20261125/full_di03/z23a_asym_z22aenc_z18ahead"),
    ("FullSoup", "2026-11-25", "Deep soup + clean mine", "rtx6000_v27_karpo_20261125/full_di03/z30c_v35a_45_v34d_30_v34c_25_fullsoup"),
    ("W36", "2026-11-26", "Early-peak (step 600)", "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000600"),
    ("W37b", "2026-11-26", "W37 prog80k+v25 (s600)", "rtx6000_v27_karpo_20261125/full_di03/v37b_early1200_prog80k_ccl64k_v25_fa2_16k_step_000600"),
    ("CB-8%", "2026-11-26", "+8% Embed basin soup", "rtx6000_v27_karpo_20261125/full_di03/z37d_anchor92_v17emb08_di03_v2"),
    ("GrandSoup", "2026-11-26", "45% W37b + 45% W37c + 10% Emb", "rtx6000_v27_karpo_20261125/full_di03/z37m_v37bc_45_45_v17_10_di03_v2"),
    ("AsymMeta", "2026-11-26", "Asym 12% enc + GrandSoup head", "rtx6000_v27_karpo_20261125/full_di03/z37af_asym_r_enc_m_head_di03_v2"),
    ("W38-Meta", "2026-11-26", "50% W38 (v26) + 50% AsymMeta", "rtx6000_v27_karpo_20261125/full_di03/z38g_z38c50_z37af50_di03_v2"),
    ("W41-HS", "2026-11-26", "Multi-head soup (W41)", "rtx6000_v27_karpo_20261125/full_di03/z41b_z37af_enc_h40m_30z38c_30w40b_di03_v2"),
    ("W51b", "2026-11-26", "Allowlisted 380M + o4 KD", "rtx6000_v54_dsbm_20261126/full_di03/v51b_z38c_tr_o4_440k_800s_best_ema"),
    ("W53a", "2026-11-26", "Gen-2 Perm-Inv + Allow380", "rtx6000_v54_dsbm_20261126/full_di03/z53a_50v51b_50w53a"),
    ("W53c-LW", "2026-11-26", "DSBM split-12 (3-way)", "rtx6000_v54_dsbm_20261126/full_di03/z53c_lw_lo12start_hi12_50_50_h40_60"),
    ("W54b-Tri", "2026-11-26", "Tri-Basin DSBM split-14", "rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s14_hi35_30c_35b_h25_35c_40b"),
    ("W54c-Quad", "2026-11-26", "Quad-Basin DSBM split-12 (main)", "rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a"),
]


def _load(rel: str) -> dict[str, Any]:
    path = RUNS_DIR / rel / "scores.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected verified receipt: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _fmt(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "---"
    return f"{float(val):.{decimals}f}"


def _extract_metrics(d: dict[str, Any]) -> dict[str, Any]:
    areas = {a["id"]: float(a["skill"]) * 100.0 for a in d.get("areas", [])}
    sc = d.get("scores", {})
    lat = d.get("latency_ms", {})
    bm = d.get("benchmarks", {})
    counts = d.get("counts", {})
    scored = sum(int(v.get("scored_requests", 0)) for v in bm.values() if isinstance(v, dict))
    return {
        "di": float(d["decision_index"]),
        "raw": float(d["raw_index"]) if d.get("raw_index") is not None else None,
        "breadth": float(sc["breadth_skill"]) if sc.get("breadth_skill") is not None else None,
        "knowledge": areas.get("knowledge"),
        "language": areas.get("language"),
        "retrieval": areas.get("retrieval"),
        "tools": areas.get("tools"),
        "arts": areas.get("arts"),
        "med": float(lat["median"]) if lat.get("median") is not None else None,
        "p95": float(lat["p95"]) if lat.get("p95") is not None else None,
        "ok": int(counts.get("ok", scored)),
        "unsupported": int(counts.get("unsupported", 0)),
        "scored": scored,
        "crux_raw": float(bm["43"]["index_raw"]) * 100.0 if "43" in bm else None,
        "crux_sk": float(bm["43"]["index_skill"]) * 100.0 if "43" in bm else None,
        "phish": float(bm["56"]["index_skill"]) * 100.0 if "56" in bm else None,
        "home": float(bm["9"]["index_skill"]) * 100.0 if "9" in bm else None,
        "apib": float(bm["3"]["index_skill"]) * 100.0 if "3" in bm else None,
    }


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def _compute_donor_stats(raw_docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    bm_anchor = raw_docs["v36e600_o1"]["benchmarks"]
    bm_donor = raw_docs["v17_emb"]["benchmarks"]
    bm_blend = raw_docs["z37d"]["benchmarks"]

    records = []
    for bid, b_anc in bm_anchor.items():
        if not b_anc.get("in_index"):
            continue
        donor_adv = (float(bm_donor[bid]["index_skill"]) - float(b_anc["index_skill"])) * 100.0
        realized = (float(bm_blend[bid]["index_skill"]) - float(b_anc["index_skill"])) * 100.0
        records.append({
            "id": bid,
            "name": str(b_anc.get("dataset", f"bm_{bid}")),
            "donor_adv": donor_adv,
            "realized": realized,
        })
    x = np.array([r["donor_adv"] for r in records], dtype=float)
    y = np.array([r["realized"] for r in records], dtype=float)
    pearson_r = float(np.corrcoef(x, y)[0, 1])
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "records": records,
        "pearson_r": pearson_r,
        "slope": float(slope),
        "intercept": float(intercept),
    }


def _compute_cardinality_stats(raw_docs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    bm_150 = raw_docs["z54c_quad_o4"]["benchmarks"]
    bm_380 = raw_docs["herb380"]["benchmarks"]

    strata = [
        ("Binary (K=2)\n(c >= 0.45)", lambda c: c >= 0.45),
        ("Medium MCQ\n(0.15 <= c < 0.45)", lambda c: 0.15 <= c < 0.45),
        ("High-K Catalogs\n(c < 0.15)", lambda c: c < 0.15),
    ]
    out = []
    for label, pred in strata:
        s150, s380, wins150 = [], [], 0
        for bid, b1 in bm_150.items():
            if not b1.get("in_index"):
                continue
            ch = float(b1["chance"])
            if pred(ch):
                v150 = float(b1["index_skill"]) * 100.0
                v380 = float(bm_380[bid]["index_skill"]) * 100.0
                s150.append(v150)
                s380.append(v380)
                if v150 > v380:
                    wins150 += 1
        m150 = float(np.mean(s150))
        m380 = float(np.mean(s380))
        out.append({
            "label": label,
            "n": len(s150),
            "mean_150": m150,
            "mean_380": m380,
            "delta": m150 - m380,
            "wins_150": wins150,
        })
    return out


def write_macros(
    receipts: dict[str, dict[str, Any]],
    donor_stats: dict[str, Any],
    card_stats: list[dict[str, Any]],
) -> None:
    best_o1 = receipts["z54c_quad_o1"]
    best_o4 = receipts["z54c_quad_o4"]
    tri_s14_o1 = receipts["z54b_tri_o1"]
    tri_s14_o4 = receipts["z54b_tri_o4"]
    w53c_lw_o1 = receipts["z53c_lw_o1"]
    w53c_lw_o4 = receipts["z53c_lw_o4"]
    w53a_o1 = receipts["z53a_o1"]
    w53a_o4 = receipts["z53a_o4"]
    w51b_o1 = receipts["v51b_o1"]
    w51b_o4 = receipts["v51b_o4"]
    w41hs_o1 = receipts["z41b_o1"]
    w41hs_o4 = receipts["z41b_o4"]
    w38_o4 = receipts["z38c_o4"]
    w38a_o4 = receipts["z38e_o4"]
    w38emb_o4 = receipts["z38d_o4"]
    w38meta_o1 = receipts["z38g_o1"]
    w41c_o1 = receipts["v41c300_o1"]
    w41c_o4 = receipts["v41c300_o4"]
    w41b_ema = receipts["v41b_ema_o1"]
    w41k_o4 = receipts["z41k_o4"]
    w42b_o1 = receipts["z42b_o1"]
    w42e_o1 = receipts["z42e_o1"]
    w42e_o4 = receipts["z42e_o4"]
    permkl_o1 = receipts["v39a600_o1"]
    permkl_o4 = receipts["v39a600_o4"]
    permkl300_o1 = receipts["v39a300_o1"]
    permkl300_o4 = receipts["v39a300_o4"]
    asym_meta_o4 = receipts["z37af_o4"]
    gs_o1 = receipts["z37m_o1"]
    gs_o4 = receipts["z37m_o4"]
    gs_arts_o4 = receipts["z37s_o4"]
    asymcb_o4 = receipts["z37r_o4"]
    w37c_o4 = receipts["v37c900_o4"]
    w37b_o4 = receipts["v37b600_o4"]
    v36_o4 = receipts["v36e600_o4"]
    v36e600 = receipts["v36e600_o1"]
    e600_m035 = receipts["v36e600_m035"]
    z30c_o1 = receipts["z30c_o1"]
    z23a_o4 = receipts["z23a_o4"]
    v36b = receipts["v36b"]
    h380 = receipts["herb380"]

    ragtruth_gain = next(r["realized"] for r in donor_stats["records"] if r["id"] == "59")
    musr_gain = next(r["realized"] for r in donor_stats["records"] if r["id"] == "32")
    gpqa_gain = next(r["realized"] for r in donor_stats["records"] if r["id"] == "25")
    pop_loss = next(r["realized"] for r in donor_stats["records"] if r["id"] == "22")

    lines = [
        "% Auto-generated by paper/build_assets.py -- do not edit manually.",
        f"\\newcommand{{\\HerbBestOOne}}{{{best_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneRaw}}{{{best_o1['raw']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneBreadth}}{{{best_o1['breadth']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneMedMs}}{{{best_o1['med']:.1f}}}",
        f"\\newcommand{{\\HerbBestOOnePNineFiveMs}}{{{best_o1['p95']:.1f}}}",
        f"\\newcommand{{\\HerbBestOOneKnow}}{{{best_o1['knowledge']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneLang}}{{{best_o1['language']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneRetr}}{{{best_o1['retrieval']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneTools}}{{{best_o1['tools']:.2f}}}",
        f"\\newcommand{{\\HerbBestOOneArts}}{{{best_o1['arts']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFour}}{{{best_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourRaw}}{{{best_o4['raw']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourBreadth}}{{{best_o4['breadth']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourMedMs}}{{{best_o4['med']:.1f}}}",
        f"\\newcommand{{\\HerbBestOFourPNineFiveMs}}{{{best_o4['p95']:.1f}}}",
        f"\\newcommand{{\\HerbBestOFourKnow}}{{{best_o4['knowledge']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourLang}}{{{best_o4['language']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourRetr}}{{{best_o4['retrieval']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourTools}}{{{best_o4['tools']:.2f}}}",
        f"\\newcommand{{\\HerbBestOFourArts}}{{{best_o4['arts']:.2f}}}",
        f"\\newcommand{{\\HerbTriDSBMOOne}}{{{tri_s14_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbTriDSBMOFour}}{{{tri_s14_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbTriDSBMMedMs}}{{{tri_s14_o1['med']:.1f}}}",
        f"\\newcommand{{\\HerbTriDSBMPNineFiveMs}}{{{tri_s14_o1['p95']:.1f}}}",
        f"\\newcommand{{\\HerbTriDSBMTools}}{{{tri_s14_o1['tools']:.2f}}}",
        f"\\newcommand{{\\HerbTriDSBMHome}}{{{tri_s14_o1['home']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveThreeCLWOOne}}{{{w53c_lw_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveThreeCLWOFour}}{{{w53c_lw_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveThreeAOOne}}{{{w53a_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveThreeAOFour}}{{{w53a_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveOneBOOne}}{{{w51b_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveOneBOFour}}{{{w51b_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMZeroDI}}{{{receipts['dsbm_s00']['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMEightDI}}{{{receipts['dsbm_s08']['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMTwelveDI}}{{{receipts['dsbm_s12']['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMFourteenDI}}{{{tri_s14_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMSixteenDI}}{{{receipts['dsbm_s16']['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMTwentyFourDI}}{{{receipts['dsbm_s24']['di']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMGainOverUnif}}{{{tri_s14_o1['di'] - receipts['dsbm_s00']['di']:+.2f}}}",
        f"\\newcommand{{\\HerbDSBMZeroHome}}{{{receipts['dsbm_s00']['home']:.2f}}}",
        f"\\newcommand{{\\HerbDSBMZeroTools}}{{{receipts['dsbm_s00']['tools']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveFourBLLRD}}{{{receipts['v54b_600']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveFourCLLRD}}{{{receipts['v54c_400']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveFiveALLRD}}{{{receipts['v55a_400']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFiveFiveBLLRD}}{{{receipts['v55b_600']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneHSOOne}}{{{w41hs_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneHSOFour}}{{{w41hs_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOOne}}{{{w41c_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFour}}{{{w41c_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourRaw}}{{{w41c_o4['raw']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourBreadth}}{{{w41c_o4['breadth']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourMedMs}}{{{w41c_o4['med']:.1f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourPNineFiveMs}}{{{w41c_o4['p95']:.1f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourKnow}}{{{w41c_o4['knowledge']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourTools}}{{{w41c_o4['tools']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneCOFourCrux}}{{{w41c_o4['crux_raw']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneBArts}}{{{w41b_ema['arts']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneBHome}}{{{w41b_ema['home']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneBTools}}{{{w41b_ema['tools']:.2f}}}",
        f"\\newcommand{{\\HerbWFourOneKToolsOFour}}{{{w41k_o4['tools']:.2f}}}",
        f"\\newcommand{{\\HerbWFourTwoBOOne}}{{{w42b_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourTwoEOOne}}{{{w42e_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbWFourTwoEOFour}}{{{w42e_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightOOne}}{{{receipts['z38c_o1']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightOFour}}{{{w38_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightAOFour}}{{{w38a_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightEmbOFour}}{{{w38emb_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightMetaOOne}}{{{w38meta_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbPermKLOOne}}{{{permkl_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbPermKLOOneArts}}{{{permkl_o1['arts']:.2f}}}",
        f"\\newcommand{{\\HerbPermKLOOneMedMs}}{{{permkl_o1['med']:.1f}}}",
        f"\\newcommand{{\\HerbPermKLOFour}}{{{permkl_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbPermKLOFourKnow}}{{{permkl_o4['knowledge']:.2f}}}",
        f"\\newcommand{{\\HerbPermKLGapThreeHundred}}{{{permkl300_o4['di'] - permkl300_o1['di']:+.2f}}}",
        f"\\newcommand{{\\HerbPermKLGapSixHundred}}{{{permkl_o4['di'] - permkl_o1['di']:+.2f}}}",
        f"\\newcommand{{\\HerbWThreeEightOrderGap}}{{{w38_o4['di'] - receipts['z38c_o1']['di']:+.2f}}}",
        f"\\newcommand{{\\HerbAsymMetaOOne}}{{{receipts['z37af_o1']['di']:.2f}}}",
        f"\\newcommand{{\\HerbAsymMetaOFour}}{{{asym_meta_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbAsymMetaOOneMedMs}}{{{receipts['z37af_o1']['med']:.1f}}}",
        f"\\newcommand{{\\HerbGrandSoupOOne}}{{{gs_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbGrandSoupOFour}}{{{gs_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbGrandSoupArtsOFour}}{{{gs_arts_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbAsymCBOFour}}{{{asymcb_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbAsymCBOFourMedMs}}{{{asymcb_o4['med']:.1f}}}",
        f"\\newcommand{{\\HerbAsymCBOFourLang}}{{{asymcb_o4['language']:.2f}}}",
        f"\\newcommand{{\\HerbAsymCBOFourRetr}}{{{asymcb_o4['retrieval']:.2f}}}",
        f"\\newcommand{{\\HerbZSevenDOOne}}{{{receipts['z37d']['di']:.2f}}}",
        f"\\newcommand{{\\HerbZSevenCOFour}}{{{receipts['z37c_o4']['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeSevenCOFour}}{{{w37c_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeSevenCOFourTools}}{{{w37c_o4['tools']:.2f}}}",
        f"\\newcommand{{\\HerbWThreeSevenBOFour}}{{{w37b_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbVSixEarlyOOne}}{{{v36e600['di']:.2f}}}",
        f"\\newcommand{{\\HerbVSixEarlyOFour}}{{{v36_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbVSixEarlyMedMs}}{{{v36e600['med']:.1f}}}",
        f"\\newcommand{{\\HerbVSevenBOOne}}{{{receipts['v37b600']['di']:.2f}}}",
        f"\\newcommand{{\\HerbVSevenCOOne}}{{{receipts['v37c900']['di']:.2f}}}",
        f"\\newcommand{{\\HerbMGateDI}}{{{e600_m035['di']:.2f}}}",
        f"\\newcommand{{\\HerbMGateMedMs}}{{{e600_m035['med']:.1f}}}",
        f"\\newcommand{{\\HerbMGatePNineFiveMs}}{{{e600_m035['p95']:.1f}}}",
        f"\\newcommand{{\\HerbFullEpochDI}}{{{v36b['di']:.2f}}}",
        f"\\newcommand{{\\HerbEarlyGainVsFull}}{{{v36e600['di'] - v36b['di']:+.2f}}}",
        f"\\newcommand{{\\HerbZThirtyCOOne}}{{{z30c_o1['di']:.2f}}}",
        f"\\newcommand{{\\HerbZTwentyThreeOFour}}{{{z23a_o4['di']:.2f}}}",
        f"\\newcommand{{\\HerbThreeEightyDI}}{{{h380['di']:.2f}}}",
        f"\\newcommand{{\\PriorOneFiftySOTADI}}{{42.75}}",
        f"\\newcommand{{\\HerbGainOverPriorSOTAOOne}}{{{best_o1['di'] - 42.75:+.2f}}}",
        f"\\newcommand{{\\HerbGainOverPriorSOTA}}{{{best_o4['di'] - 42.75:+.2f}}}",
        f"\\newcommand{{\\HerbStartDI}}{{25.82}}",
        f"\\newcommand{{\\HerbTotalGainOOne}}{{{best_o1['di'] - 25.82:+.2f}}}",
        f"\\newcommand{{\\HerbTotalGainOFour}}{{{best_o4['di'] - 25.82:+.2f}}}",
        f"\\newcommand{{\\HerbScoredRequests}}{{{best_o1['scored']:,}}}",
        f"\\newcommand{{\\HerbDonorPearsonR}}{{{donor_stats['pearson_r']:.3f}}}",
        f"\\newcommand{{\\HerbDonorRagtruthGain}}{{{ragtruth_gain:+.2f}}}",
        f"\\newcommand{{\\HerbDonorMusrGain}}{{{musr_gain:+.2f}}}",
        f"\\newcommand{{\\HerbDonorGpqaGain}}{{{gpqa_gain:+.2f}}}",
        f"\\newcommand{{\\HerbDonorPopLoss}}{{{pop_loss:+.2f}}}",
        f"\\newcommand{{\\HerbBinaryDeltaVsThreeEighty}}{{{card_stats[0]['delta']:+.2f}}}",
        f"\\newcommand{{\\HerbMedKDeltaVsThreeEighty}}{{{card_stats[1]['delta']:+.2f}}}",
        f"\\newcommand{{\\HerbHighKDeltaVsThreeEighty}}{{{card_stats[2]['delta']:+.2f}}}",
        f"\\newcommand{{\\HerbHighKWinsVsThreeEighty}}{{{card_stats[2]['wins_150']}/{card_stats[2]['n']}}}",
    ]
    (GEN_DIR / "metrics_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_main(receipts: dict[str, dict[str, Any]]) -> None:
    rows = [
        (r"\textbf{Herb-150M-W54c-QuadDSBM} (HF \texttt{main})", r"\texttt{--orders 1}", receipts["z54c_quad_o1"], True),
        (r"\textbf{Herb-150M-W54b-TriDSBM} (2.3\,ms s14)", r"\texttt{--orders 1}", receipts["z54b_tri_o1"], True),
        (r"\textbf{Herb-150M-W54c-TriCD} (38.62 Br.)", r"\texttt{--orders 1}", receipts["z54c_tricd_o1"], True),
        (r"\textbf{Herb-150M-W53c-LW} (3-way s12)", r"\texttt{--orders 1}", receipts["z53c_lw_o1"], True),
        (r"Herb-150M-W53c (3-way uniform)", r"\texttt{--orders 1}", receipts["z53c_4293_o1"], False),
        (r"Herb-150M-W53a (Gen-2 Allow380)", r"\texttt{--orders 1}", receipts["z53a_o1"], False),
        (r"Herb-150M-W51b (Allow380 + o4 KD)", r"\texttt{--orders 1}", receipts["v51b_o1"], False),
        (r"Herb-150M-W41-HeadSoup (prior \texttt{main})", r"\texttt{--orders 1}", receipts["z41b_o1"], False),
        (r"Herb-150M-W41c-Frozen (standalone)", r"\texttt{--orders 1}", receipts["v41c300_o1"], False),
        (r"Herb-150M-W39-PermKL (standalone)", r"\texttt{--orders 1}", receipts["v39a600_o1"], False),
        (r"\textbf{Herb-150M-W54c-QuadDSBM} (HF \texttt{main})", r"\texttt{--orders 4}", receipts["z54c_quad_o4"], True),
        (r"\textbf{Herb-150M-W53c-LW} (all-time Br.)", r"\texttt{--orders 4}", receipts["z53c_lw_o4"], True),
        (r"\textbf{Herb-150M-W54b-TriDSBM} (s14)", r"\texttt{--orders 4}", receipts["z54b_tri_o4"], True),
        (r"\textbf{Herb-150M-W53a} (Gen-2)", r"\texttt{--orders 4}", receipts["z53a_o4"], True),
        (r"\textbf{Herb-150M-W51b} (Allow380 + o4 KD)", r"\texttt{--orders 4}", receipts["v51b_o4"], True),
        (r"Herb-150M-W38 (branch)", r"\texttt{--orders 4}", receipts["z38c_o4"], False),
        (r"Herb-150M-W41c-Frozen (standalone)", r"\texttt{--orders 4}", receipts["v41c300_o4"], False),
        (r"Herb-150M-W39-PermKL (standalone)", r"\texttt{--orders 4}", receipts["v39a600_o4"], False),
        (r"Herb-380M (scale ref.)", r"\texttt{--orders 1}", receipts["herb380"], False),
        (AMBER_150M["label"], AMBER_150M["orders"], AMBER_150M, False),
    ]

    best_150_di = max(r[2]["di"] for r in rows[:-2])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\caption{Official Decision Index 0.3 main results (\HerbScoredRequests{} scoreable requests across 37 index benchmarks and 6 diagnostic benchmarks; \texttt{140,178 ok / 0 unsupported}; 442 suite-excluded). \textbf{Herb-150M-W54c-QuadDSBM} (\texttt{main}) establishes a new 150M single-pass state of the art at \textbf{\HerbBestOOne{}} DI (\texttt{--orders 1}, \HerbGainOverPriorSOTAOOne{} over Amber 150M at \PriorOneFiftySOTADI{}, \HerbBestOOneMedMs{}\,ms median) and reaches \textbf{\HerbBestOFour{}} DI under 4-order option averaging (\texttt{--orders 4}, \HerbBestOFourMedMs{}\,ms median, \HerbGainOverPriorSOTA{} over Amber 150M), while \textbf{Herb-150M-W54b-TriDSBM} reaches \HerbTriDSBMOOne{} \texttt{o1} at \HerbTriDSBMMedMs{}\,ms median.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccccc@{}}",
        r"\toprule",
        r"\textbf{Model Variant} & \textbf{Mode} & \textbf{DI} & \textbf{Raw} & \textbf{Br.} & \textbf{Know.} & \textbf{Lang.} & \textbf{Retr.} & \textbf{Tools} & \textbf{Arts} & \textbf{Med/p95 (ms)} \\",
        r"\midrule",
    ]
    for idx, (label, mode, m, is_bold_row) in enumerate(rows):
        if idx in (10, 18):
            lines.append(r"\midrule")
        di_str = f"\\textbf{{{m['di']:.2f}}}" if abs(m["di"] - best_150_di) < 1e-6 or is_bold_row else f"{m['di']:.2f}"
        lat_str = f"{m['med']:.1f}/{m['p95']:.1f}" if m.get("med") is not None else "---"
        line = (
            f"{label} & {mode} & {di_str} & {_fmt(m.get('raw'))} & {_fmt(m.get('breadth'))} & "
            f"{_fmt(m.get('knowledge'))} & {_fmt(m.get('language'))} & {_fmt(m.get('retrieval'))} & "
            f"{_fmt(m.get('tools'))} & {_fmt(m.get('arts'))} & {lat_str} \\\\"
        )
        lines.append(line)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (GEN_DIR / "tab_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_early_peak(receipts: dict[str, dict[str, Any]]) -> None:
    items = [
        ("300", r"Herb-150M-W36 (step 300)", receipts["v36e300"]),
        ("600", r"\textbf{Herb-150M-W36 (step 600)}", receipts["v36e600_o1"]),
        ("900", r"Herb-150M-W36 (step 900)", receipts["v36e900"]),
        ("1,200", r"Herb-150M-W36 (final EMA)", receipts["v36e_ema"]),
        ("4,456", r"Herb-150M-W36-FullEpoch (1-epoch control)", receipts["v36b"]),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\caption{Controlled optimization-horizon ablation on the identical Wave 36 state-machine + causal-logic mixture (\texttt{--orders 1}). Training through a full epoch (\texttt{4,456} steps) drops \HerbEarlyGainVsFull{} DI points below \texttt{step 600}, eroding calibration on PhishNChips (\texttt{56}) and Knowledge.}",
        r"\label{tab:early_peak}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}rlccccccccc@{}}",
        r"\toprule",
        r"\textbf{Step} & \textbf{Checkpoint Horizon} & \textbf{DI} & \textbf{Raw} & \textbf{Breadth} & \textbf{Know.} & \textbf{Tools} & \textbf{Arts} & \textbf{Phish} & \textbf{Home} & \textbf{CRUX (raw)} \\",
        r"\midrule",
    ]
    best_di = max(m["di"] for _, _, m in items)
    for idx, (step, name, m) in enumerate(items):
        if idx == 4:
            lines.append(r"\midrule")
        di_s = f"\\textbf{{{m['di']:.2f}}}" if abs(m["di"] - best_di) < 1e-6 else f"{m['di']:.2f}"
        lines.append(
            f"{step} & {name} & {di_s} & {_fmt(m['raw'])} & {_fmt(m['breadth'])} & "
            f"{_fmt(m['knowledge'])} & {_fmt(m['tools'])} & {_fmt(m['arts'])} & "
            f"{_fmt(m['phish'], 1)} & {_fmt(m['home'])} & {_fmt(m['crux_raw'])} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (GEN_DIR / "tab_early_peak.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_ablations(receipts: dict[str, dict[str, Any]]) -> None:
    sections = [
        ("Architecture \\& Backbone Family", [
            (r"Pure \texttt{CosineSpanHead} (Wave 6a control)", receipts["v6a_cos"], "845K head baseline"),
            (r"\texttt{HybridSetAttentionHead} (Wave 6a)", receipts["v6a_sab"], "+0.61 DI, +2.66 Arts"),
            (r"KLM-1.6 99M recurrent control (Wave 15)", receipts["v15_klm"], "133.4 ms med.; 18.91 DI"),
            (r"UltraBERT-150M bidirectional (Wave 14)", receipts["v14_soup"], "27.9 ms med.; 38.62 DI"),
        ]),
        ("Cross-Basin \\& Asymmetric Encoder/Head Souping (Waves 17--38)", [
            (r"Herb-150M-EmbedDonor (\texttt{UltraBERT-Embed} Karpo)", receipts["v17_emb"], r"44.04\% CRUXEval; 89.5 Phish"),
            (r"Herb-150M-W36 (0\% Embed anchor)", receipts["v36e600_o1"], r"13.94 Know / 34.04 CRUX"),
            (r"Herb-150M-CrossBasin-8\% (92\% W36 + 8\% Embed)", receipts["z37d"], r"+0.21 DI over W36; 14.46 Know"),
            (r"Herb-150M-GrandSoup (45\% W37b + 45\% W37c + 10\% Emb)", receipts["z37m_o1"], r"2.3 ms med.; 65.56 Retr / 85.7 Phish"),
            (r"\textbf{Herb-150M-AsymCB} (12\% Emb enc + 6\% Emb head)", receipts["z37r_o1"], r"2.3 ms med.; 38.38 Br / 65.38 Retr"),
            (r"\textbf{Herb-150M-AsymMeta} (AsymCB enc + GrandSoup head)", receipts["z37af_o1"], r"2.9 ms med.; 45.33 Lang / 65.45 Retr"),
            (r"Wave 38 Arts arm (\texttt{v38b\_step900}, 3.5$\times$ \texttt{v26} KD)", receipts["v38b900"], r"31.65 Arts / 44.79 Lang (3.1 ms)"),
        ]),
        ("Inference-Time Option-Order Ensembling", [
            (r"Herb-150M-W36 (\texttt{--orders 1} / \texttt{m=0.35} / \texttt{o4})", receipts["v36e600_m035"], r"m=0.35 cuts p95 2.3$\times$ (o4: 42.53)"),
            (r"Herb-150M-AsymCB (\texttt{--orders 4})", receipts["z37r_o4"], f"{receipts['z37r_o4']['med']:.1f} / {receipts['z37r_o4']['p95']:.1f} ms (65.60 Retr / 45.44 Lang)"),
            (r"Herb-150M-GrandSoup (\texttt{--orders 4})", receipts["z37m_o4"], f"{receipts['z37m_o4']['med']:.1f} / {receipts['z37m_o4']['p95']:.1f} ms ({receipts['z37m_o4']['breadth']:.2f} Br; {receipts['z37m_o4']['retrieval']:.2f} Retr)"),
            (r"Herb-150M-AsymMeta (\texttt{--orders 4})", receipts["z37af_o4"], f"{receipts['z37af_o4']['med']:.1f} / {receipts['z37af_o4']['p95']:.1f} ms ({receipts['z37af_o4']['breadth']:.2f} Br; {receipts['z37af_o4']['language']:.2f} Lang)"),
            (r"Herb-150M-W38-A (\texttt{--orders 4})", receipts["z38e_o4"], f"{receipts['z38e_o4']['med']:.1f} / {receipts['z38e_o4']['p95']:.1f} ms ({receipts['z38e_o4']['breadth']:.2f} Br; 34.74 CRUX)"),
            (r"\textbf{Herb-150M-W38 (\texttt{--orders 4})}", receipts["z38c_o4"], f"{receipts['z38c_o4']['med']:.1f} / {receipts['z38c_o4']['p95']:.1f} ms (prior W38 o4 peak; {receipts['z38c_o4']['arts']:.2f} Arts)"),
        ]),
        ("Wave 39 Permutation-Consistency KL Regularization", [
            (r"Herb-150M-W38 baseline (no PermKL, \texttt{o1} / \texttt{o4})", receipts["z38c_o1"], f"o4={receipts['z38c_o4']['di']:.2f} (o4 - o1 gap = +0.37)"),
            (r"W39-PermKL ($\lambda_{\mathrm{perm}}=0.35$, step 300, \texttt{o1})", receipts["v39a300_o1"], f"2.3 ms; o4={receipts['v39a300_o4']['di']:.2f} (gap = +0.24)"),
            (r"\textbf{W39-PermKL ($\lambda_{\mathrm{perm}}=0.35$, step 600, \texttt{o1})}", receipts["v39a600_o1"], f"2.3 ms; 31.60 Arts; o4={receipts['v39a600_o4']['di']:.2f} (gap = +0.17)"),
            (r"\textbf{W39-PermKL ($\lambda_{\mathrm{perm}}=0.35$, step 600, \texttt{o4})}", receipts["v39a600_o4"], f"{receipts['v39a600_o4']['med']:.1f} / {receipts['v39a600_o4']['p95']:.1f} ms (standalone unsouped)"),
            (r"W39-PermKL-50 ($\lambda_{\mathrm{perm}}=0.50$, step 300, \texttt{o1})", receipts["v39b300_o1"], f"2.9 ms; o4={receipts['v39b300_o4']['di']:.2f} (gap = +0.26)"),
        ]),
        ("Wave 40--42 Encoder vs.\\ Head Localization \\& Mode Connectivity", [
            (r"W41a-HeadFocus ($\eta_{\mathrm{enc}}=2.5\times 10^{-7}$, step 300, \texttt{o1})", receipts["v41a300_o1"], "30.46 Arts; souped z41i: 42.69 o1 / 42.79 o4"),
            (r"\textbf{W41c-Frozen ($\eta_{\mathrm{enc}}=0$, step 300, \texttt{o1} / \texttt{o4})}", receipts["v41c300_o4"], f"38.68 Br (W41 record); 35.79 CRUX; o1={receipts['v41c300_o1']['di']:.2f}"),
            (r"W41b-FullEnc ($\eta_{\mathrm{enc}}=1.6\times 10^{-6}$, EMA, \texttt{o1})", receipts["v41b_ema_o1"], f"32.23 Arts (+2.09); 17.05 Home (+3.41); 61.42 Tools"),
            (r"\textbf{W41-HeadSoup (AsymMeta enc + 3-head soup, \texttt{o1})}", receipts["z41b_o1"], f"2.3 / 21.7 ms; 38.39 Br (prior HF main; o4={receipts['z41b_o4']['di']:.2f})"),
            (r"\textbf{W42-HeadSoup (AsymMeta enc + 4-head soup, \texttt{o1})}", receipts["z42e_o1"], f"2.3 / 21.7 ms; 38.39 Br; o4={receipts['z42e_o4']['di']:.2f}"),
            (r"W42-CrossBasin (15\% W41b enc + W42-HS head, \texttt{o1})", receipts["z42b_o1"], "Encoder basin barrier (-0.08 vs W42-HS)"),
        ]),
        ("Wave 51--53 Allowlisted Multi-Scale Teacher Trust-Region \\& Gen-2 Self-Distillation", [
            (r"W51b-Allow380 (380M + W38 \texttt{o4} TR-KD, EMA, \texttt{o1})", receipts["v51b_o1"], f"{receipts['v51b_o1']['med']:.1f} / {receipts['v51b_o1']['p95']:.1f} ms (o4={receipts['v51b_o4']['di']:.2f})"),
            (r"W53a-Gen2 (Perm-Inv + Allow380 soup, \texttt{o1} / \texttt{o4})", receipts["z53a_o1"], f"2.9 / 25.0 ms (o4={receipts['z53a_o4']['di']:.2f})"),
            (r"W53c-Enc (3-way lower-enc anchor soup, \texttt{o1})", receipts["z53c_4293_o1"], "2.3 / 21.8 ms (Gen-2 anchor for DSBM)"),
            (r"W53c-LW (DSBM split-12, 3-way, \texttt{o1} / \texttt{o4})", receipts["z53c_lw_o1"], f"2.3 / 21.8 ms (o4={receipts['z53c_lw_o4']['di']:.2f}, 38.83 Br)"),
        ]),
        ("Wave 54--55 Depth-Stratified Basin Merging (DSBM) \\& Steep-LLRD Scaling", [
            (r"DSBM $s=0$ (Uniform 3-way soup, layers 0--23 + head, \texttt{o1})", receipts["dsbm_s00"], f"{receipts['dsbm_s00']['home']:.2f} Home; un-anchored early layers"),
            (r"DSBM $s=8$ (Anchor layers 0--7, merge 8--23 + head, \texttt{o1})", receipts["dsbm_s08"], f"{receipts['dsbm_s08']['home']:.2f} Home (+2.27 vs uniform)"),
            (r"DSBM $s=12$ (Anchor layers 0--11, merge 12--23 + head, \texttt{o1})", receipts["dsbm_s12"], f"{receipts['dsbm_s12']['home']:.2f} Home (+3.41)"),
            (r"\textbf{DSBM $s=14$ / W54b-Tri (Anchor 0--13, 3-way, \texttt{o1})}", receipts["z54b_tri_o1"], f"2.3 / 21.8 ms; {receipts['z54b_tri_o1']['home']:.2f} Home (o4={receipts['z54b_tri_o4']['di']:.2f})"),
            (r"DSBM $s=16$ (Anchor layers 0--15, merge 16--23 + head, \texttt{o1})", receipts["dsbm_s16"], f"{receipts['dsbm_s16']['home']:.2f} Home (narrower upper band)"),
            (r"DSBM $s=24$ (Head-only merge, frozen 0--23, \texttt{o1})", receipts["dsbm_s24"], f"{receipts['dsbm_s24']['home']:.2f} Home (misses mid-high sem. merge)"),
            (r"W54b / W55b Steep-LLRD Gen-3 / Gen-4 (single model, \texttt{o1})", receipts["v54b_600"], f"2.3 / 21.7 ms; Gen-4 W55b={receipts['v55b_600']['di']:.2f}"),
            (r"W54c-TriCD (DSBM $s=12$ w/ W54c Gen-3 arm, \texttt{o1})", receipts["z54c_tricd_o1"], "3.1 / 28.4 ms (38.62 Br)"),
            (r"\textbf{Herb-150M-Quad-DSBM (\texttt{z54c\_quad\_s12}, \texttt{o1})}", receipts["z54c_quad_o1"], f"3.1 / 28.2 ms (150M o1 SOTA; +{receipts['z54c_quad_o1']['di'] - 42.75:.2f} vs Amber)"),
            (r"\textbf{Herb-150M-Quad-DSBM (\texttt{z54c\_quad\_s12}, \texttt{o4})}", receipts["z54c_quad_o4"], f"{receipts['z54c_quad_o4']['med']:.1f} / {receipts['z54c_quad_o4']['p95']:.1f} ms (38.81 Br; 62.15 Tools)"),
        ]),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{0.85}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Controlled architectural, asymmetric cross-basin, teacher-scaling, permutation-KL, encoder--head localization, allowlisted trust-region, and Wave 54--55 Depth-Stratified Basin Merging (DSBM) ablations on Decision Index 0.3.}",
        r"\label{tab:ablations}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Experiment / Configuration} & \textbf{DI} & \textbf{Raw} & \textbf{Breadth} & \textbf{Know.} & \textbf{Tools} & \textbf{Key Latency / Signal} \\",
        r"\midrule",
    ]
    for g_idx, (group_name, group_rows) in enumerate(sections):
        if g_idx > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{group_name}}}}} \\\\")
        for label, m, note in group_rows:
            lines.append(
                f"{label} & {m['di']:.2f} & {_fmt(m['raw'])} & {_fmt(m['breadth'])} & "
                f"{_fmt(m['knowledge'])} & {_fmt(m['tools'])} & {note} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (GEN_DIR / "tab_ablations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_provenance(receipts: dict[str, dict[str, Any]]) -> None:
    rows = [
        ("Herb-150M (Quad-DSBM)", r"\texttt{z54c\_dsbm\_quad\_s12\_hi30\_20c\_15b\_20d\_15a}", r"HF \texttt{main} (\texttt{9d0e4262})", f"{receipts['z54c_quad_o1']['di']:.2f}", f"{receipts['z54c_quad_o4']['di']:.2f}", r"Split-12 DSBM across 5 Gen-2/Gen-3 basins"),
        ("Herb-150M-Tri-DSBM", r"\texttt{z54b\_dsbm\_tri\_s14\_hi35\_30c\_35b\_h25\_35c\_40b}", r"\texttt{runs/} receipt", f"{receipts['z54b_tri_o1']['di']:.2f}", f"{receipts['z54b_tri_o4']['di']:.2f}", r"Split-14 3-way DSBM (2.3 ms \texttt{o1} optimum)"),
        ("Herb-150M-W54c-TriCD", r"\texttt{z54c\_dsbm\_tri\_cd\_s12\_hi35\_30c\_35d\_h25\_35c\_40d}", r"\texttt{runs/} receipt", f"{receipts['z54c_tricd_o1']['di']:.2f}", "---", r"Split-12 3-way DSBM w/ W54c Gen-3 arm"),
        ("Herb-150M-W53c-LW", r"\texttt{z53c\_lw\_lo12start\_hi12\_50\_50\_h40\_60}", r"\texttt{runs/} receipt", f"{receipts['z53c_lw_o1']['di']:.2f}", f"{receipts['z53c_lw_o4']['di']:.2f}", r"2-way Split-12 DSBM (38.83 Br \texttt{o4})"),
        ("Herb-150M-W53c-Enc", r"\texttt{z53c\_enc50\_50\_h30\_55\_15}", r"\texttt{runs/} receipt", f"{receipts['z53c_4293_o1']['di']:.2f}", "---", r"3-way Gen-2 lower-layer DSBM anchor"),
        ("Herb-150M-W53a", r"\texttt{z53a\_50v51b\_50w53a}", r"\texttt{runs/} receipt", f"{receipts['z53a_o1']['di']:.2f}", f"{receipts['z53a_o4']['di']:.2f}", r"50\% W51b + 50\% Gen-2 Perm-Inv"),
        ("Herb-150M-W51b", r"\texttt{v51b\_z38c\_tr\_o4\_440k\_800s\_best\_ema}", r"\texttt{runs/} receipt", f"{receipts['v51b_o1']['di']:.2f}", f"{receipts['v51b_o4']['di']:.2f}", r"Allowlisted 380M + W38 \texttt{o4} trust-region KD"),
        ("Herb-150M-W54b-LLRD", r"\texttt{v54b\_steep\_llrd\_gen3\_460k\_800s\_step\_000600}", r"\texttt{runs/} receipt", f"{receipts['v54b_600']['di']:.2f}", "---", r"Steep-LLRD Gen-3 specialist (2.3 ms)"),
        ("Herb-150M-W54c-LLRD", r"\texttt{v54c\_llrd65\_gen3\_460k\_800s\_step\_000400}", r"\texttt{runs/} receipt", f"{receipts['v54c_400']['di']:.2f}", "---", r"Steep-LLRD Gen-3 specialist (LLRD 0.65)"),
        ("Herb-150M-W55b-Gen4", r"\texttt{v55b\_gen4\_v47\_llrd60\_800s\_step\_000600}", r"\texttt{runs/} receipt", f"{receipts['v55b_600']['di']:.2f}", "---", r"Gen-4 on v47 60k real allowlisted corpus"),
        ("Herb-150M-W41-HeadSoup", r"\texttt{z41b\_z37af\_enc\_h40m\_30z38c\_30w40b}", r"prior \texttt{main} (\texttt{7e528bff})", f"{receipts['z41b_o1']['di']:.2f}", f"{receipts['z41b_o4']['di']:.2f}", r"AsymMeta enc + 40m/30W38/30W40b head"),
        ("Herb-150M-W42-HeadSoup", r"\texttt{z42e\_z37af\_enc\_h35m\_20z38c\_20w40b\_25v41b}", r"\texttt{runs/} receipt", f"{receipts['z42e_o1']['di']:.2f}", f"{receipts['z42e_o4']['di']:.2f}", r"AsymMeta enc + 4-head meta-soup"),
        ("Herb-150M-W41c-Frozen", r"\texttt{v41c\_z41b\_frozen\_v39am4x\_py25x\_step\_000300}", r"\texttt{runs/} receipt", f"{receipts['v41c300_o1']['di']:.2f}", f"{receipts['v41c300_o4']['di']:.2f}", r"Frozen W41-HS enc; head-only (300s)"),
        ("Herb-150M-W41p-HeadSoup", r"\texttt{z41p\_z41b\_enc\_h50z41b\_50w41c}", r"\texttt{runs/} receipt", f"{receipts['z41p_o1']['di']:.2f}", f"{receipts['z41p_o4']['di']:.2f}", r"W41-HS enc + 50/50 W41c head"),
        ("Herb-150M-W41i", r"\texttt{z41i\_asym\_z41b\_enc\_h50z41b\_50w41a}", r"\texttt{runs/} receipt", f"{receipts['z41i_o1']['di']:.2f}", f"{receipts['z41i_o4']['di']:.2f}", r"W41-HS enc + 50/50 W41a head"),
        ("Herb-150M-W41k", r"\texttt{z41k\_w41b50\_z41b50}", r"\texttt{runs/} receipt", f"{receipts['z41k_o1']['di']:.2f}", f"{receipts['z41k_o4']['di']:.2f}", r"50\% W41b-FullEnc + 50\% W41-HS"),
        ("Herb-150M-W41b-FullEnc", r"\texttt{v41b\_z37f\_v39am35x\_py2x\_best\_ema}", r"\texttt{runs/} receipt", f"{receipts['v41b_ema_o1']['di']:.2f}", f"{receipts['v41b300_o4']['di']:.2f}", r"Full-enc Arts/Home arm (z37f basin)"),
        ("Herb-150M-W40g", r"\texttt{z40g\_asym\_z37af\_enc\_w40b\_head}", r"\texttt{runs/} receipt", f"{receipts['z40g_o1']['di']:.2f}", f"{receipts['z40g_o4']['di']:.2f}", r"AsymMeta enc + W40b v26-3.5x head"),
        ("Herb-150M-W38", r"\texttt{z38c\_w38b50\_z37m50}", r"\texttt{z38c-w38b50-z37m50}", f"{receipts['z38c_o1']['di']:.2f}", f"{receipts['z38c_o4']['di']:.2f}", r"50\% W38-B (v26) + 50\% GrandSoup"),
        ("Herb-150M-W38-A", r"\texttt{z38e\_w38a35\_z37af65}", r"\texttt{runs/} receipt", f"{receipts['z38e_o1']['di']:.2f}", f"{receipts['z38e_o4']['di']:.2f}", r"35\% W38-A + 65\% AsymMeta"),
        ("Herb-150M-AsymMeta", r"\texttt{z37af\_asym\_r\_enc\_m\_head}", r"prior \texttt{main}", f"{receipts['z37af_o1']['di']:.2f}", f"{receipts['z37af_o4']['di']:.2f}", r"AsymCB enc + GrandSoup head"),
        ("Herb-150M-W38-Emb", r"\texttt{z38d\_w38b92\_v17emb08}", r"\texttt{runs/} receipt", f"{receipts['z38d_o1']['di']:.2f}", f"{receipts['z38d_o4']['di']:.2f}", r"92\% W38-B + 8\% EmbedDonor"),
        ("Herb-150M-W38-Meta", r"\texttt{z38g\_z38c50\_z37af50}", r"\texttt{runs/} receipt", f"{receipts['z38g_o1']['di']:.2f}", "---", r"50\% W38 + 50\% AsymMeta"),
        ("Herb-150M-W39-PermKL", r"\texttt{v39a\_permkl\_step\_000600\_rescued}", r"\texttt{runs/} receipt", f"{receipts['v39a600_o1']['di']:.2f}", f"{receipts['v39a600_o4']['di']:.2f}", r"$\lambda_{\mathrm{perm}}=0.35$ PermKL from GrandSoup"),
        ("Herb-150M-W39-PermKL-50", r"\texttt{v39b\_permkl50\_step\_000300\_rescued}", r"\texttt{runs/} receipt", f"{receipts['v39b300_o1']['di']:.2f}", f"{receipts['v39b300_o4']['di']:.2f}", r"$\lambda_{\mathrm{perm}}=0.50$ PermKL from AsymMeta"),
        ("Herb-150M-GrandSoup", r"\texttt{z37m\_v37bc\_45\_45\_v17\_10}", r"\texttt{runs/} receipt", f"{receipts['z37m_o1']['di']:.2f}", f"{receipts['z37m_o4']['di']:.2f}", r"45\% W37b + 45\% W37c + 10\% Emb"),
        ("Herb-150M-GrandSoup-Arts", r"\texttt{z37s\_z37m70\_z37f30}", r"\texttt{runs/} receipt", f"{receipts['z37s_o1']['di']:.2f}", f"{receipts['z37s_o4']['di']:.2f}", r"70\% GrandSoup + 30\% W37-D Arts"),
        ("Herb-150M-AsymCB", r"\texttt{z37r\_asym\_v37bcd12\_enc\_v37bc06\_head}", r"\texttt{runs/} receipt", f"{receipts['z37r_o1']['di']:.2f}", f"{receipts['z37r_o4']['di']:.2f}", r"12\% Emb enc / 6\% Emb head"),
        ("Herb-150M-CrossBasin-8\\%", r"\texttt{z37d\_anchor92\_v17emb08}", r"prior \texttt{main} (\texttt{147fb866})", f"{receipts['z37d']['di']:.2f}", f"{receipts['z37d_o4']['di']:.2f}", r"92\% W36 + 8\% EmbedDonor"),
        ("Herb-150M-CrossBasin-5\\%", r"\texttt{z37c\_anchor95\_v17emb05}", r"\texttt{runs/} receipt", f"{receipts['z37c']['di']:.2f}", f"{receipts['z37c_o4']['di']:.2f}", r"95\% W36 + 5\% EmbedDonor"),
        ("Herb-150M-W37c", r"\texttt{v37c\_early1200\_bb4233\_step\_000900}", r"\texttt{runs/} receipt", f"{receipts['v37c900']['di']:.2f}", f"{receipts['v37c900_o4']['di']:.2f}", r"Track 1 + Track 2 (step 900)"),
        ("Herb-150M-W37b", r"\texttt{v37b\_early1200\_prog80k\_step\_000600}", r"\texttt{v37b-early600}", f"{receipts['v37b600']['di']:.2f}", f"{receipts['v37b600_o4']['di']:.2f}", r"80k prog + 64k logic + v25"),
        ("Herb-150M-W36", r"\texttt{v36\_early1200\_sm96k\_ccl96k\_step\_000600}", r"\texttt{v36-early600-sm96k-ccl96k}", f"{receipts['v36e600_o1']['di']:.2f}", f"{receipts['v36e600_o4']['di']:.2f}", r"96k SM + 96k CCL (step 600)"),
        ("Herb-150M-W36-FullEpoch", r"\texttt{v36b\_z30c\_v36sm\_ccl96k\_sgd}", r"\texttt{runs/} receipt", f"{receipts['v36b']['di']:.2f}", "---", r"1-epoch control (4,456 steps)"),
        ("Herb-150M-FullSoup", r"\texttt{z30c\_v35a\_45\_v34d\_30\_v34c\_25}", r"\texttt{runs/} receipt", f"{receipts['z30c_o1']['di']:.2f}", f"{receipts['z30c_o4']['di']:.2f}", r"3-way converged soup init"),
        ("Herb-150M-AsymSoup", r"\texttt{z23a\_asym\_z22aenc\_z18ahead}", r"\texttt{runs/} receipt", f"{receipts['z23a_o1']['di']:.2f}", f"{receipts['z23a_o4']['di']:.2f}", r"Asymmetric enc/head soup"),
        ("Herb-150M-EmbedDonor", r"\texttt{v17\_emb\_s2\_q1\_o1}", r"\texttt{runs/} receipt", f"{receipts['v17_emb']['di']:.2f}", "---", r"\texttt{UltraBERT-Embed} Karpo donor"),
        ("Herb-380M", r"\texttt{v11\_1\_380m\_anchor\_5050\_q1\_o1}", r"\texttt{runs/} receipt", f"{receipts['herb380']['di']:.2f}", "---", r"380M scale reference"),
    ]
    lines = [
        r"\begin{table*}[h!]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{Exact 1-to-1 provenance mapping between clean manuscript names and internal run/checkpoint identifiers in \texttt{runs/} and \texttt{ericlewis/herb-150m}.}",
        r"\label{tab:provenance}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllrrl@{}}",
        r"\toprule",
        r"\textbf{Manuscript Name} & \textbf{Internal Checkpoint / Run Tag} & \textbf{Hub / Artifact Ref.} & \textbf{DI (o1)} & \textbf{DI (o4)} & \textbf{Role / Recipe} \\",
        r"\midrule",
    ]
    for mname, tag, hub, o1, o4, role in rows:
        lines.append(f"{mname} & {tag} & {hub} & {o1} & {o4} & {role} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (GEN_DIR / "tab_provenance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_per_benchmark(raw_docs: dict[str, dict[str, Any]]) -> None:
    d_o1 = raw_docs["z54c_quad_o1"]
    d_o4 = raw_docs["z54c_quad_o4"]
    d_v17 = raw_docs["v17_emb"]
    d_380 = raw_docs["herb380"]

    bm_to_area: dict[int, str] = {}
    area_short = {
        "knowledge": "Know.",
        "language": "Lang.",
        "retrieval": "Retr.",
        "tools": "Tools",
        "arts": "Arts",
    }
    for a in d_o1.get("areas", []):
        for bid in a.get("benchmarks", []):
            bm_to_area[int(bid)] = area_short.get(a["id"], a["id"])

    lines = [
        r"{\scriptsize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{1.9pt}",
        r"\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{3.0cm}lrrrrrrrr@{}}",
        r"\caption{Complete 43-benchmark Official Decision Index 0.3 breakdown comparing \textbf{Herb-150M} Quad-DSBM (\texttt{o1}: \HerbBestOOne{}, \texttt{o4}: \HerbBestOFour{}), \textbf{Herb-150M-EmbedDonor}, and \textbf{Herb-380M}. Values are percentages.}\label{tab:per_benchmark}\\",
        r"\toprule",
        r"\textbf{ID} & \textbf{Dataset} & \textbf{Area} & \textbf{Reqs} & \textbf{Ch.} & \textbf{Quad o1 R} & \textbf{Quad o1 Sk} & \textbf{Quad o4 R} & \textbf{Quad o4 Sk} & \textbf{Emb Sk} & \textbf{380M Sk} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{ID} & \textbf{Dataset} & \textbf{Area} & \textbf{Reqs} & \textbf{Ch.} & \textbf{Quad o1 R} & \textbf{Quad o1 Sk} & \textbf{Quad o4 R} & \textbf{Quad o4 Sk} & \textbf{Emb Sk} & \textbf{380M Sk} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    bms_o1 = d_o1["benchmarks"]
    bms_o4 = d_o4["benchmarks"]
    bms_v17 = d_v17["benchmarks"]
    bms_380 = d_380["benchmarks"]

    ordered = sorted(bms_o1.items(), key=lambda kv: (not bool(kv[1].get("in_index")), bm_to_area.get(int(kv[0]), "zzz"), int(kv[0])))
    printed_non_index_sep = False
    for bid, b1 in ordered:
        in_idx = bool(b1.get("in_index"))
        if not in_idx and not printed_non_index_sep:
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{11}{@{}l}{\textit{Diagnostic benchmarks excluded from official Decision Index aggregation (\texttt{in\_index=false})}} \\")
            printed_non_index_sep = True
        area_lbl = bm_to_area.get(int(bid), "Aux.")
        ds_name = _tex_escape(str(b1.get("dataset", f"bm_{bid}")))
        reqs = f"{int(b1['requests']):,}"
        ch = f"{float(b1['chance']) * 100.0:.1f}"
        o1_r = f"{float(b1['index_raw']) * 100.0:.2f}"
        o1_s = f"{float(b1['index_skill']) * 100.0:.2f}"
        b4 = bms_o4.get(bid, {})
        o4_r = f"{float(b4['index_raw']) * 100.0:.2f}" if b4 else "---"
        o4_s = f"{float(b4['index_skill']) * 100.0:.2f}" if b4 else "---"
        bv17 = bms_v17.get(bid, {})
        v17_s = f"{float(bv17['index_skill']) * 100.0:.2f}" if bv17 else "---"
        b380 = bms_380.get(bid, {})
        h380_s = f"{float(b380['index_skill']) * 100.0:.2f}" if b380 else "---"
        lines.append(f"{bid} & {ds_name} & {area_lbl} & {reqs} & {ch} & {o1_r} & {o1_s} & {o4_r} & {o4_s} & {v17_s} & {h380_s} \\\\")
    lines.append(r"\end{longtable}")
    lines.append(r"}")
    (GEN_DIR / "tab_per_benchmark.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_progression(receipts: dict[str, dict[str, Any]]) -> None:
    _configure_matplotlib()
    labels, dis = [], []
    for short, _, _, rel in PROGRESSION_RUNS:
        m = _extract_metrics(_load(rel))
        labels.append(short)
        dis.append(m["di"])

    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    x = np.arange(len(labels))
    ax.plot(x, dis, marker="o", linewidth=2.0, markersize=4.6, color="#1f4e79", label="Herb-150M (--orders 1)")

    idx_w38 = labels.index("W38-Meta")
    idx_w53 = labels.index("W53c-LW")
    idx_w54q = labels.index("W54c-Quad")
    ax.scatter([idx_w38], [receipts["z38c_o4"]["di"]], marker="D", s=50, zorder=5, color="#8e44ad",
               label=f"Herb-150M-W38 (--orders 4: {receipts['z38c_o4']['di']:.2f})")
    ax.scatter([idx_w53], [receipts["z53c_lw_o4"]["di"]], marker="^", s=62, zorder=5, color="#16a085",
               label=f"Herb-150M-W53c-LW (--orders 4: {receipts['z53c_lw_o4']['di']:.2f})")
    ax.scatter([idx_w54q], [receipts["z54c_quad_o4"]["di"]], marker="*", s=155, zorder=6, color="#c0392b",
               label=f"Herb-150M Quad-DSBM (--orders 4: {receipts['z54c_quad_o4']['di']:.2f})")

    ax.axhline(42.75, color="#d35400", linestyle="--", linewidth=1.3, label="Prior 150M SOTA: Amber 150M (42.75)")
    ax.axhline(receipts["herb380"]["di"], color="#27ae60", linestyle=":", linewidth=1.4, label=f"Herb-380M scale ref. ({receipts['herb380']['di']:.2f})")

    ann_offsets = {
        0: (0, 6),
        5: (0, 6),
        9: (0, 6),
        12: (0, -13),
        17: (0, -13),
        20: (0, -13),
        len(x) - 1: (-6, -14),
    }
    for xi, yi in zip(x, dis):
        if xi in ann_offsets:
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=ann_offsets[xi], ha="center", fontsize=7.4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.0)
    ax.set_ylabel("Official Decision Index 0.3")
    ax.set_ylim(24.0, 47.0)
    ax.set_title("Herb-150M Trajectory Across Training Waves (W4-W55) on Official DI 0.3")
    ax.legend(loc="lower right", frameon=True, fontsize=7.1)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_progression.{ext}")
    plt.close(fig)


def plot_early_peak(receipts: dict[str, dict[str, Any]]) -> None:
    _configure_matplotlib()
    steps = [300, 600, 900, 1200, 4456]
    keys = ["v36e300", "v36e600_o1", "v36e900", "v36e_ema", "v36b"]
    dis = [receipts[k]["di"] for k in keys]
    breadths = [receipts[k]["breadth"] for k in keys]
    phish = [receipts[k]["phish"] for k in keys]
    crux = [receipts[k]["crux_raw"] for k in keys]
    home = [receipts[k]["home"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    x = np.arange(len(steps))
    step_labels = ["300", "600", "900", "1,200\n(EMA)", "4,456\n(1 epoch)"]

    ax1.plot(x, dis, marker="o", linewidth=2.0, color="#1f4e79", label="Decision Index")
    ax1.plot(x, breadths, marker="s", linewidth=1.7, linestyle="--", color="#2e86c1", label="Breadth Skill")
    ax1.axvline(1, color="#1f4e79", linestyle=":", alpha=0.5)
    ax1.annotate(f"{dis[1]:.2f}", (1, dis[1]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, fontweight="bold")
    ax1.annotate(f"{dis[-1]:.2f}", (4, dis[-1]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(step_labels)
    ax1.set_ylabel("Skill Score (0-100)")
    ax1.set_ylim(37.2, 42.98)
    ax1.set_title("(a) Aggregate DI vs. Horizon")
    ax1.legend(loc="center right", frameon=True)

    ax2.plot(x, phish, marker="o", linewidth=1.8, color="#117864", label="PhishNChips (skill)")
    ax2.plot(x, crux, marker="^", linewidth=1.8, color="#b03a2e", label="CRUXEval (raw %)")
    ax2.plot(x, home, marker="d", linewidth=1.8, color="#7d3c98", label="Home Appliance (skill)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(step_labels)
    ax2.set_ylabel("Benchmark Score (%)")
    ax2.set_title("(b) Late-Epoch Calibration Drift")
    ax2.legend(loc="center right", frameon=True, fontsize=7.5)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_early_peak.{ext}")
    plt.close(fig)


def plot_area_profile(receipts: dict[str, dict[str, Any]]) -> None:
    _configure_matplotlib()
    areas = ["knowledge", "language", "retrieval", "tools", "arts"]
    area_labels = ["Knowledge", "Language", "Retrieval", "Tools", "Arts"]

    o1 = [receipts["z54c_quad_o1"][a] for a in areas]
    o4 = [receipts["z54c_quad_o4"][a] for a in areas]
    amb = [AMBER_150M[a] for a in areas]
    h380 = [receipts["herb380"][a] for a in areas]

    x = np.arange(len(areas))
    w = 0.20
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.bar(x - 1.5 * w, o1, w, label=f"Quad-DSBM (o1: {receipts['z54c_quad_o1']['di']:.2f})", color="#2e86c1")
    ax.bar(x - 0.5 * w, o4, w, label=f"Quad-DSBM (o4: {receipts['z54c_quad_o4']['di']:.2f})", color="#1b4f72")
    ax.bar(x + 0.5 * w, amb, w, label="Amber 150M (prior SOTA: 42.75)", color="#d35400")
    ax.bar(x + 1.5 * w, h380, w, label=f"Herb-380M ({receipts['herb380']['di']:.2f})", color="#27ae60")

    ax.set_xticks(x)
    ax.set_xticklabels(area_labels)
    ax.set_ylabel("Area Skill (0-100)")
    ax.set_ylim(0, 84)
    ax.set_title("Decision Index 0.3 Five-Area Skill Profile")
    ax.legend(ncol=2, loc="upper left", frameon=True)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_area_profile.{ext}")
    plt.close(fig)


def plot_latency_pareto(receipts: dict[str, dict[str, Any]]) -> None:
    _configure_matplotlib()
    # (label, metrics, color, off_med, ha_med, off_p95, ha_p95)
    pts = [
        ("FullSoup (o1)", receipts["z30c_o1"], "#2e86c1", (6, -3), "left", (-6, -3), "right"),
        ("W36 (m=0.35)", receipts["v36e600_m035"], "#8e44ad", (6, -3), "left", (6, -3), "left"),
        ("CB-8% (o1: 42.54)", receipts["z37d"], "#1f4e79", (6, -3), "left", (6, -3), "left"),
        ("W41-HS (o1: 42.70)", receipts["z41b_o1"], "#0b5345", (6, -3), "left", (6, -3), "left"),
        ("W51b (o1: 42.87)", receipts["v51b_o1"], "#2980b9", (6, -4), "left", (6, -4), "left"),
        ("Tri-s14 (o1: 43.00)", receipts["z54b_tri_o1"], "#117864", (-6, -2), "right", (-5, -5), "right"),
        ("Quad-s12 (o1: 43.01)", receipts["z54c_quad_o1"], "#1f4e79", (-6, 5), "right", (-6, 6), "right"),
        ("W38 (o4: 42.95)", receipts["z38c_o4"], "#b03a2e", (6, -4), "left", (6, -4), "left"),
        ("W51b (o4: 43.07)", receipts["v51b_o4"], "#884ea0", (6, -3), "left", (6, -3), "left"),
        ("Tri-s14 (o4: 43.12)", receipts["z54b_tri_o4"], "#16a085", (6, -1), "left", (6, -2), "left"),
        ("Quad-s12 (o4: 43.14)", receipts["z54c_quad_o4"], "#c0392b", (-6, 5), "right", (-6, 5), "right"),
        ("AsymSoup (o4)", receipts["z23a_o4"], "#b7950b", (0, 8), "center", (0, 8), "center"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.35))
    for lbl, m, col, off1, ha1, off2, ha2 in pts:
        ax1.scatter([m["med"]], [m["di"]], s=54, color=col, zorder=4)
        ax1.annotate(lbl, (m["med"], m["di"]), textcoords="offset points", xytext=off1, ha=ha1, fontsize=6.5)
        ax2.scatter([m["p95"]], [m["di"]], s=54, color=col, zorder=4)
        ax2.annotate(lbl, (m["p95"], m["di"]), textcoords="offset points", xytext=off2, ha=ha2, fontsize=6.5)

    for ax, xlabel, xlim in ((ax1, "Median Latency (ms)", (-3.8, 12.6)), (ax2, "p95 Latency (ms)", (-64, 175))):
        ax.axhline(42.75, color="#d35400", linestyle="--", linewidth=1.1, label="Prior 150M SOTA (42.75)")
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(42.02, 43.27)
    ax1.set_ylabel("Official Decision Index 0.3")
    ax1.set_title("(a) Median Latency vs. Accuracy")
    ax2.set_title("(b) Tail (p95) Latency vs. Accuracy")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.4)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_latency_pareto.{ext}")
    plt.close(fig)


def plot_donor_transfer(raw_docs: dict[str, dict[str, Any]], donor_stats: dict[str, Any]) -> None:
    _configure_matplotlib()
    recs = donor_stats["records"]
    x = np.array([r["donor_adv"] for r in recs])
    y = np.array([r["realized"] for r in recs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    colors = np.where(y >= 0, "#1f618d", "#b03a2e")
    ax1.scatter(x, y, s=34, c=colors, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=4)
    xs = np.linspace(x.min() - 1.5, x.max() + 1.5, 100)
    ax1.plot(xs, donor_stats["slope"] * xs + donor_stats["intercept"], color="#2c3e50", linestyle="--", linewidth=1.3,
             label=f"OLS fit (r = {donor_stats['pearson_r']:.3f})")
    ax1.axhline(0.0, color="#7f8c8d", linewidth=0.8, alpha=0.7)
    ax1.axvline(0.0, color="#7f8c8d", linewidth=0.8, alpha=0.7)

    callouts = {
        "59": (-78, -2, "RAGTruth"),
        "32": (-62, 4, "MuSR"),
        "25": (-62, -4, "GPQA"),
        "2": (6, 5, "ToolRet"),
        "22": (6, 4, "POP909-CL"),
        "39": (-44, -11, "FinEntity"),
    }
    for r in recs:
        if r["id"] in callouts:
            dx, dy, short_nm = callouts[r["id"]]
            ax1.annotate(f"{short_nm} ({r['realized']:+.2f})", (r["donor_adv"], r["realized"]),
                         textcoords="offset points", xytext=(dx, dy), fontsize=6.9, color="#1b2631")

    ax1.text(0.03, 0.94, "Basin regularization\n(donor < anchor, yet +gain)", transform=ax1.transAxes,
             fontsize=6.9, va="top", color="#566573", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax1.text(0.97, 0.94, "Direct skill\ntransfer", transform=ax1.transAxes,
             fontsize=6.9, va="top", ha="right", color="#1b4f72", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))

    ax1.set_xlabel("Donor Advantage: EmbedDonor - W36 (skill pts)")
    ax1.set_ylabel("Realized 8% Gain: CrossBasin-8% - W36")
    ax1.set_title("(a) Transfer + Basin Regularization (n=37)")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    short_map = {
        "59": "RAGTruth",
        "9": "Home Appl.",
        "56": "PhishNChips",
        "58": "BBH",
        "61": "HoVer",
        "62": "When2Call",
        "64": "New Yorker",
        "25": "GPQA Diam.",
        "50": "Habermas",
    }
    sorted_recs = sorted(recs, key=lambda r: r["realized"])
    chosen = sorted_recs[:4] + sorted_recs[-8:]
    names_b = [short_map.get(r["id"], r["name"]) for r in chosen]
    vals_b = [r["realized"] for r in chosen]
    cols_b = ["#b03a2e" if v < 0 else "#1f618d" for v in vals_b]
    yb = np.arange(len(chosen))
    ax2.barh(yb, vals_b, color=cols_b, height=0.68, alpha=0.9)
    ax2.axvline(0.0, color="#2c3e50", linewidth=0.9)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(names_b, fontsize=7.3)
    ax2.set_xlim(-5.2, 5.4)
    ax2.set_xlabel("Realized Skill Shift (pts)")
    ax2.set_title("(b) Top Gaining vs. Trading-Off Benchmarks")
    for yi, v in zip(yb, vals_b):
        offset = 0.14 if v >= 0 else -0.14
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offset, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=6.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_donor_transfer.{ext}")
    plt.close(fig)


def plot_150m_vs_380m(receipts: dict[str, dict[str, Any]], card_stats: list[dict[str, Any]]) -> None:
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.15), gridspec_kw={"width_ratios": [1.05, 1.05]})

    x = np.arange(len(card_stats))
    w = 0.34
    m150 = [s["mean_150"] for s in card_stats]
    m380 = [s["mean_380"] for s in card_stats]
    ax1.bar(x - w / 2, m150, w, color="#1b4f72", label=f"Herb-150M Quad (o4: {receipts['z54c_quad_o4']['di']:.2f})")
    ax1.bar(x + w / 2, m380, w, color="#27ae60", label=f"Herb-380M (o1: {receipts['herb380']['di']:.2f})")

    for xi, s in enumerate(card_stats):
        top = max(s["mean_150"], s["mean_380"])
        col = "#1b4f72" if s["delta"] > 0 else "#7f8c8d"
        ax1.text(xi, top + 1.4, f"Delta: {s['delta']:+.2f}\n(150M wins {s['wins_150']}/{s['n']})",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold" if s["delta"] > 0 else "normal", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s["label"] for s in card_stats], fontsize=7.8)
    ax1.set_ylabel("Mean Benchmark Skill (0-100)")
    ax1.set_ylim(0, 68)
    ax1.set_title("(a) Scaling by Candidate Cardinality")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.2)

    areas = ["knowledge", "language", "retrieval", "tools", "arts"]
    area_labels = ["Knowledge", "Language", "Retrieval", "Tools", "Arts"]
    best = receipts["z54c_quad_o4"]
    d_380 = [best[a] - receipts["herb380"][a] for a in areas]

    ya = np.arange(len(areas))
    cols = ["#1b4f72" if v >= 0 else "#7f8c8d" for v in d_380]
    ax2.barh(ya, d_380, height=0.52, color=cols, alpha=0.92)
    ax2.axvline(0.0, color="#2c3e50", linewidth=0.9)
    ax2.set_yticks(ya)
    ax2.set_yticklabels(area_labels)
    ax2.set_xlim(-12.5, 9.0)
    ax2.set_ylim(-0.6, 4.7)
    ax2.set_xlabel("Area Skill Difference: Herb-150M Quad (o4) - Herb-380M")
    ax2.set_title("(b) Capacity vs. Distillation by Area")

    for yi, v3 in enumerate(d_380):
        ax2.text(
            v3 + (0.25 if v3 >= 0 else -0.25),
            yi,
            f"{v3:+.2f}",
            va="center",
            ha="left" if v3 >= 0 else "right",
            fontsize=7.3,
            fontweight="bold" if v3 >= 0 else "normal",
            color="#1b4f72" if v3 >= 0 else "#566573",
        )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_150m_vs_380m.{ext}")
    plt.close(fig)


def plot_dsbm_depth(receipts: dict[str, dict[str, Any]]) -> None:
    _configure_matplotlib()
    splits = [0, 8, 12, 14, 16, 24]
    keys = ["dsbm_s00", "dsbm_s08", "dsbm_s12", "z54b_tri_o1", "dsbm_s16", "dsbm_s24"]
    dis = [receipts[k]["di"] for k in keys]
    homes = [receipts[k]["home"] for k in keys]
    tools = [receipts[k]["tools"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.15), gridspec_kw={"width_ratios": [1.1, 1.05]})

    ax1.plot(splits, dis, marker="o", linewidth=2.1, markersize=5.8, color="#1b4f79", label="3-way Tri-Basin DSBM (--orders 1)")
    ax1.scatter([12], [receipts["z54c_quad_o1"]["di"]], marker="*", s=145, zorder=6, color="#c0392b",
                label=f"Quad-DSBM s=12 (o1: {receipts['z54c_quad_o1']['di']:.2f})")
    ax1.axhline(42.75, color="#d35400", linestyle="--", linewidth=1.1, label="Prior 150M SOTA (42.75)")
    for s, v in zip(splits, dis):
        off = (0, -13) if s in (12, 24) else (0, 6)
        ax1.annotate(f"{v:.2f}", (s, v), textcoords="offset points", xytext=off, ha="center", fontsize=7.3,
                     fontweight="bold" if s == 14 else "normal")
    ax1.annotate(f"{receipts['z54c_quad_o1']['di']:.2f}", (12, receipts["z54c_quad_o1"]["di"]),
                 textcoords="offset points", xytext=(-16, 6), ha="center", fontsize=7.5, fontweight="bold", color="#c0392b")
    ax1.set_xticks(splits)
    ax1.set_xlabel("DSBM Depth Split s (Anchor 0..s-1, Merge s..23 + Head)")
    ax1.set_ylabel("Official DI 0.3 (--orders 1)")
    ax1.set_ylim(42.70, 43.07)
    ax1.set_title("(a) Controlled 6-Point DSBM Depth Curve")
    ax1.legend(loc="lower right", frameon=True, fontsize=6.9)

    l_tools, = ax2.plot(splits, tools, marker="^", linewidth=1.9, color="#117864", label="Tools Area (skill %)")
    ax2.set_xticks(splits)
    ax2.set_xlabel("DSBM Depth Split s")
    ax2.set_ylabel("Tools Area Skill (%)", color="#117864")
    ax2.tick_params(axis="y", colors="#117864")
    ax2.set_ylim(60.55, 62.45)

    ax2_twin = ax2.twinx()
    l_home, = ax2_twin.plot(splits, homes, marker="s", linewidth=1.9, color="#7d3c98", label="Home Appliance (skill %)")
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.set_ylabel("Home Appliance Skill (%)", color="#7d3c98")
    ax2_twin.tick_params(axis="y", colors="#7d3c98")
    ax2_twin.set_ylim(11.6, 20.6)

    for s, tv in zip(splits, tools):
        if s in (0, 12, 16, 24):
            off_t = (10, 6) if s == 0 else ((0, 7) if s != 24 else (0, -12))
            ax2.annotate(f"{tv:.2f}", (s, tv), textcoords="offset points", xytext=off_t, ha="center", fontsize=6.8, color="#117864")
    for s, hv in zip(splits, homes):
        if s in (0, 8, 12, 14):
            off_h = (10, -11) if s == 0 else ((0, -11) if s in (8, 12) else (0, 6))
            ax2_twin.annotate(f"{hv:.2f}", (s, hv), textcoords="offset points", xytext=off_h, ha="center", fontsize=6.8, color="#7d3c98")

    ax2.set_title("(b) Structural Localization (Dual Axes)")
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="lower right", frameon=True, fontsize=6.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_dsbm_depth.{ext}")
    plt.close(fig)


def main() -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    run_paths = {
        "v36e300": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000300",
        "v36e600_o1": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000600",
        "v36e900": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000900",
        "v36e_ema": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_final_ema",
        "v36e600_m035": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000600_orders4_m035",
        "v36e600_o4": "rtx6000_v27_karpo_20261125/full_di03/v36_early1200_bb_sm96k_ccl96k_fa2_16k_step_000600_orders4",
        "v36b": "rtx6000_v27_karpo_20261125/full_di03/v36b_z30c_v36sm_ccl96k_sgd_16k_di03_v2",
        "v37b600": "rtx6000_v27_karpo_20261125/full_di03/v37b_early1200_prog80k_ccl64k_v25_fa2_16k_step_000600",
        "v37b600_o4": "rtx6000_v27_karpo_20261125/full_di03/v37b_early1200_prog80k_ccl64k_v25_fa2_16k_step_000600_orders4_di03_v2",
        "v37c900": "rtx6000_v27_karpo_20261125/full_di03/v37c_early1200_bb4233_v37_15x_v26_3x_16k_step_000900_di03_v2",
        "v37c900_o4": "rtx6000_v27_karpo_20261125/full_di03/v37c_step_000900_orders4",
        "z37c": "rtx6000_v27_karpo_20261125/full_di03/z37c_anchor95_v17emb05",
        "z37c_o4": "rtx6000_v27_karpo_20261125/full_di03/z37c_anchor95_v17emb05_orders4_di03_v2",
        "z37d": "rtx6000_v27_karpo_20261125/full_di03/z37d_anchor92_v17emb08_di03_v2",
        "z37d_o4": "rtx6000_v27_karpo_20261125/full_di03/z37d_anchor92_v17emb08_orders4_di03_v2",
        "z37m_o1": "rtx6000_v27_karpo_20261125/full_di03/z37m_v37bc_45_45_v17_10_di03_v2",
        "z37m_o4": "rtx6000_v27_karpo_20261125/full_di03/z37m_v37bc_45_45_v17_10_orders4_di03_v2",
        "z37s_o1": "rtx6000_v27_karpo_20261125/full_di03/z37s_z37m70_z37f30_di03_v2",
        "z37s_o4": "rtx6000_v27_karpo_20261125/full_di03/z37s_z37m70_z37f30_orders4_di03_v2",
        "z37w_o1": "rtx6000_v27_karpo_20261125/full_di03/z37w_asym_bcd12_enc_bc03_head_di03_v2",
        "z37r_o1": "rtx6000_v27_karpo_20261125/full_di03/z37r_asym_v37bcd12_enc_v37bc06_head_di03_v2",
        "z37r_o4": "rtx6000_v27_karpo_20261125/full_di03/z37r_asym_v37bcd12_enc_v37bc06_head_orders4_di03_v2",
        "z37af_o1": "rtx6000_v27_karpo_20261125/full_di03/z37af_asym_r_enc_m_head_di03_v2",
        "z37af_o4": "rtx6000_v27_karpo_20261125/full_di03/z37af_asym_r_enc_m_head_orders4_di03_v2",
        "v38b900": "rtx6000_v27_karpo_20261125/full_di03/v38b_early1200_z37f_arts_v26_35x_w34_16k_step_000900_di03_v2",
        "z38c_o1": "rtx6000_v27_karpo_20261125/full_di03/z38c_w38b50_z37m50_di03_v2",
        "z38c_o4": "rtx6000_v27_karpo_20261125/full_di03/z38c_w38b50_z37m50_orders4_di03_v2",
        "z38e_o1": "rtx6000_v27_karpo_20261125/full_di03/z38e_w38a35_z37af65_di03_v2",
        "z38e_o4": "rtx6000_v27_karpo_20261125/full_di03/z38e_w38a35_z37af65_orders4_di03_v2",
        "z38d_o1": "rtx6000_v27_karpo_20261125/full_di03/z38d_w38b92_v17emb08_di03_v2",
        "z38d_o4": "rtx6000_v27_karpo_20261125/full_di03/z38d_w38b92_v17emb08_orders4_di03_v2",
        "z38g_o1": "rtx6000_v27_karpo_20261125/full_di03/z38g_z38c50_z37af50_di03_v2",
        "v39a300_o1": "rtx6000_v27_karpo_20261125/full_di03/v39a_permkl_z37m_v26_2x_w34_16k_step_000300_di03_v2",
        "v39a300_o4": "rtx6000_v27_karpo_20261125/full_di03/v39a_permkl_z37m_v26_2x_w34_16k_step_000300_orders4_di03_v2",
        "v39a600_o1": "rtx6000_v27_karpo_20261125/full_di03/v39a_permkl_z37m_v26_2x_w34_16k_step_000600_rescued_di03_v2",
        "v39a600_o4": "rtx6000_v27_karpo_20261125/full_di03/v39a_permkl_z37m_v26_2x_w34_16k_step_000600_rescued_orders4_di03_v2",
        "v39b300_o1": "rtx6000_v27_karpo_20261125/full_di03/v39b_permkl50_z37af_v26_2x_w34_16k_step_000300_rescued_di03_v2",
        "v39b300_o4": "rtx6000_v27_karpo_20261125/full_di03/v39b_permkl50_z37af_v26_2x_w34_16k_step_000300_rescued_orders4_di03_v2",
        "z41b_o1": "rtx6000_v27_karpo_20261125/full_di03/z41b_z37af_enc_h40m_30z38c_30w40b_di03_v2",
        "z41b_o4": "rtx6000_v27_karpo_20261125/full_di03/z41b_z37af_enc_h40m_30z38c_30w40b_orders4_di03_v2",
        "z41c_o1": "rtx6000_v27_karpo_20261125/full_di03/z41c_z37af_enc_h35m_30z38c_25w40b_10v17_di03_v2",
        "z42e_o1": "rtx6000_v27_karpo_20261125/full_di03/z42e_z37af_enc_h35m_20z38c_20w40b_25v41b_di03_v2",
        "z42e_o4": "rtx6000_v27_karpo_20261125/full_di03/z42e_z37af_enc_h35m_20z38c_20w40b_25v41b_orders4_di03_v2",
        "z42b_o1": "rtx6000_v27_karpo_20261125/full_di03/z42b_enc85z37af_15v41b_h45m_25z38c_30v41b_di03_v2",
        "v40b300_o1": "rtx6000_v27_karpo_20261125/full_di03/v40b_z37af_v26_35x_noperm_16k_step_000300_di03_v2",
        "v40b300_o4": "rtx6000_v27_karpo_20261125/full_di03/v40b_z37af_v26_35x_noperm_16k_step_000300_orders4_di03_v2",
        "z40g_o1": "rtx6000_v27_karpo_20261125/full_di03/z40g_asym_z37af_enc_w40b_head_di03_v2",
        "z40g_o4": "rtx6000_v27_karpo_20261125/full_di03/z40g_asym_z37af_enc_w40b_head_orders4_di03_v2",
        "v41c300_o1": "rtx6000_v27_karpo_20261125/full_di03/v41c_z41b_frozen_v39am4x_py25x_16k_step_000300_di03_v2",
        "v41c300_o4": "rtx6000_v27_karpo_20261125/full_di03/v41c_z41b_frozen_v39am4x_py25x_16k_step_000300_orders4_di03_v2",
        "z41p_o1": "rtx6000_v27_karpo_20261125/full_di03/z41p_z41b_enc_h50z41b_50w41c_di03_v2",
        "z41p_o4": "rtx6000_v27_karpo_20261125/full_di03/z41p_z41b_enc_h50z41b_50w41c_orders4_di03_v2",
        "v41a300_o1": "rtx6000_v27_karpo_20261125/full_di03/v41a_z41b_headfocus_v39am35x_py2x_16k_step_000300_di03_v2",
        "z41i_o1": "rtx6000_v27_karpo_20261125/full_di03/z41i_asym_z41b_enc_h50z41b_50w41a_di03_v2",
        "z41i_o4": "rtx6000_v27_karpo_20261125/full_di03/z41i_asym_z41b_enc_h50z41b_50w41a_orders4_di03_v2",
        "v41b_ema_o1": "rtx6000_v27_karpo_20261125/full_di03/v41b_z37f_v39am35x_py2x_w37t80k_16k_best_ema_di03_v2",
        "v41b300_o4": "rtx6000_v27_karpo_20261125/full_di03/v41b_z37f_v39am35x_py2x_w37t80k_16k_step_000300_orders4_di03_v2",
        "z41k_o1": "rtx6000_v27_karpo_20261125/full_di03/z41k_w41b50_z41b50_di03_v2",
        "z41k_o4": "rtx6000_v27_karpo_20261125/full_di03/z41k_w41b50_z41b50_orders4_di03_v2",
        "z41n_o1": "rtx6000_v27_karpo_20261125/full_di03/z41n_w41b50_z38c50_di03_v2",
        "z30c_o1": "rtx6000_v27_karpo_20261125/full_di03/z30c_v35a_45_v34d_30_v34c_25_fullsoup",
        "z30c_o4": "rtx6000_v27_karpo_20261125/full_di03/z30c_v35a_45_v34d_30_v34c_25_fullsoup_orders4",
        "z23a_o1": "rtx6000_v27_karpo_20261125/full_di03/z23a_asym_z22aenc_z18ahead",
        "z23a_o4": "rtx6000_v27_karpo_20261125/full_di03/z23a_asym_z22aenc_z18ahead_orders4",
        "herb380": "rtx6000_v11_wave11_20261122/full_di03/v11_1_380m_anchor_5050_q1_o1",
        "v6a_cos": "rtx6000_v6a_full_di03_20261120/v6a_cos_v4_s42_s2",
        "v6a_sab": "rtx6000_v6a_full_di03_20261120/v6a_sab_v4_s42_s2",
        "v15_klm": "rtx6000_v15_klm16_20261123/full_di03/v15_klm_s2_q1_o1",
        "v14_soup": "rtx6000_v14_qwen3_kd_20261123/full_di03/v14_soup_3way_eq_q1_o1",
        "v17_emb": "rtx6000_v17_karpo_kd_20261124/full_di03/v17_emb_s2_q1_o1",
        "v51b_o1": "rtx6000_v54_dsbm_20261126/full_di03/v51b_z38c_tr_o4_440k_800s_best_ema",
        "v51b_o4": "rtx6000_v54_dsbm_20261126/full_di03/v51b_z38c_tr_o4_440k_800s_best_ema_orders4",
        "v53b_600": "rtx6000_v54_dsbm_20261126/full_di03/v53b_gen2_v51b4287_440k_1200s_step_000600",
        "v53b_600_o4": "rtx6000_v54_dsbm_20261126/full_di03/v53b_gen2_v51b4287_440k_1200s_step_000600_orders4",
        "v53c_ema": "rtx6000_v54_dsbm_20261126/full_di03/v53c_perminv_gen2_440k_1000s_best_ema",
        "v53d_600": "rtx6000_v54_dsbm_20261126/full_di03/v53d_z38c_gen2_440k_1200s_step_000600",
        "v54a_ema": "rtx6000_v54_dsbm_20261126/full_di03/v54a_gen3_z53c4293_v46_460k_1000s_best_ema",
        "v54b_600": "rtx6000_v54_dsbm_20261126/full_di03/v54b_steep_llrd_gen3_460k_800s_step_000600",
        "v54c_400": "rtx6000_v54_dsbm_20261126/full_di03/v54c_llrd65_gen3_460k_800s_step_000400",
        "v55a_400": "rtx6000_v54_dsbm_20261126/full_di03/v55a_gen4_v47_llrd72_800s_step_000400",
        "v55b_600": "rtx6000_v54_dsbm_20261126/full_di03/v55b_gen4_v47_llrd60_800s_step_000600",
        "z53a_o1": "rtx6000_v54_dsbm_20261126/full_di03/z53a_50v51b_50w53a",
        "z53a_o4": "rtx6000_v54_dsbm_20261126/full_di03/z53a_50v51b_50w53a_orders4",
        "z53c_4293_o1": "rtx6000_v54_dsbm_20261126/full_di03/z53c_enc50_50_h30_55_15",
        "z53c_lw_o1": "rtx6000_v54_dsbm_20261126/full_di03/z53c_lw_lo12start_hi12_50_50_h40_60",
        "z53c_lw_o4": "rtx6000_v54_dsbm_20261126/full_di03/z53c_lw_lo12start_hi12_50_50_h40_60_orders4",
        "dsbm_s00": "rtx6000_v54_dsbm_20261126/full_di03/z55a_dsbm_tri_s00_unif",
        "dsbm_s08": "rtx6000_v54_dsbm_20261126/full_di03/z55a_dsbm_tri_s08",
        "dsbm_s12": "rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s12_hi40_30c_30b_h30_35c_35b",
        "z54b_tri_o1": "rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s14_hi35_30c_35b_h25_35c_40b",
        "z54b_tri_o4": "rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s14_hi35_30c_35b_h25_35c_40b_orders4",
        "dsbm_s16": "rtx6000_v54_dsbm_20261126/full_di03/z55a_dsbm_tri_s16",
        "dsbm_s24": "rtx6000_v54_dsbm_20261126/full_di03/z55a_dsbm_tri_s24_headonly",
        "z54c_tricd_o1": "rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_tri_cd_s12_hi35_30c_35d_h25_35c_40d",
        "z54c_quad_o1": "rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a",
        "z54c_quad_o4": "rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a_orders4",
        "z55g2_gen3head": "rtx6000_v54_dsbm_20261126/full_di03/z55g2_quad_s12_gen3head16",
        "z55g_meta50": "rtx6000_v54_dsbm_20261126/full_di03/z55g_meta_50quad4301_50tri4300",
    }
    raw_docs = {k: _load(rel) for k, rel in run_paths.items()}
    receipts = {k: _extract_metrics(d) for k, d in raw_docs.items()}
    donor_stats = _compute_donor_stats(raw_docs)
    card_stats = _compute_cardinality_stats(raw_docs)

    write_macros(receipts, donor_stats, card_stats)
    write_tab_main(receipts)
    write_tab_early_peak(receipts)
    write_tab_ablations(receipts)
    write_tab_provenance(receipts)
    write_tab_per_benchmark(raw_docs)

    plot_progression(receipts)
    plot_early_peak(receipts)
    plot_area_profile(receipts)
    plot_latency_pareto(receipts)
    plot_donor_transfer(raw_docs, donor_stats)
    plot_150m_vs_380m(receipts, card_stats)
    plot_dsbm_depth(receipts)
    print(f"GENERATED_PAPER_ASSETS_OK tables=6 figures=7 dir={PAPER_DIR}")


if __name__ == "__main__":
    main()
