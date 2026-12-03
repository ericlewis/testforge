#!/usr/bin/env python3
"""Evaluate and summarize HER-20 Step B matched data-replacement control vs pre-registered criteria."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


def _extract_stress_slice(report: Mapping[str, Any], key: str | None) -> dict[str, Any]:
    metrics = report["metrics"]
    blk = metrics["overall"] if key is None else metrics["by_area"].get(key, {})
    if not blk:
        return {}
    return {
        "n_families": int(blk.get("n_families", 0)),
        "acc_o1_base": float(blk.get("acc_o1_base", 0.0)),
        "acc_all": float(blk.get("acc_all", 0.0)),
        "cf_both_acc": float(blk.get("cf_both_correct_flip_rate", 0.0)),
        "cf_target_acc": float(blk.get("cf_target_acc", 0.0)),
        "brier_all": float(blk.get("brier_all", 0.0)),
        "ece_all": float(blk.get("ece_all", 0.0)),
        "nll_all": float(blk.get("nll_all", 0.0)),
        "order_flip": float(blk.get("order_flip_rate", 0.0)),
        "rename_flip": float(blk.get("rename_flip_rate", 0.0)),
        "uuid_flip": float(blk.get("uuid_flip_rate", 0.0)),
        "para_flip": float(blk.get("paraphrase_flip_rate", 0.0)),
        "brier_skill": float(blk.get("brier_skill_score", 0.0)),
    }


def _extract_replay(report: Mapping[str, Any]) -> dict[str, Any]:
    ov = report["overall"]
    cal = report["probability_calibration"]["overall"]
    return {
        "total_scenarios": int(report.get("total_scenarios", 0)),
        "action_accuracy": float(ov["action_accuracy"]),
        "decisive_accuracy": float(ov["decisive_accuracy"]),
        "abstention_recall": float(ov["abstention_recall"]),
        "catastrophic_error_rate": float(ov["catastrophic_error_rate"]),
        "aurc": float(ov["aurc"]),
        "soft_nll": float(cal["soft_nll"]),
        "brier": float(cal["brier"]),
        "ece": float(cal["ece"]),
    }


def evaluate_preregistered_step_b(
    *,
    models: Mapping[str, Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare Replacement (`hf` and `wise_a70`) vs Matched Control under pre-registered rules."""
    rules = protocol["preregistered_criteria"]

    def _check_variant(rep_name: str, ctrl_name: str) -> dict[str, Any]:
        rep = models[rep_name]
        ctrl = models[ctrl_name]
        base = models["base"]

        rep_dj_ev = rep["disjoint"]["by_area"]["evidence_grounding"]
        ctrl_dj_ev = ctrl["disjoint"]["by_area"]["evidence_grounding"]
        rep_dj_sc = rep["disjoint"]["by_area"]["ordinal_scoring"]
        ctrl_dj_sc = ctrl["disjoint"]["by_area"]["ordinal_scoring"]

        rep_sg_ev = rep["sealed_gate"]["by_area"]["evidence_grounding"]
        ctrl_sg_ev = ctrl["sealed_gate"]["by_area"]["evidence_grounding"]
        rep_sg_sc = rep["sealed_gate"]["by_area"]["ordinal_scoring"]
        ctrl_sg_sc = ctrl["sealed_gate"]["by_area"]["ordinal_scoring"]

        d_dj_ev_acc = round(rep_dj_ev["acc_o1_base"] - ctrl_dj_ev["acc_o1_base"], 5)
        d_dj_ev_cf = round(rep_dj_ev["cf_both_acc"] - ctrl_dj_ev["cf_both_acc"], 5)
        d_dj_sc_acc = round(rep_dj_sc["acc_o1_base"] - ctrl_dj_sc["acc_o1_base"], 5)
        d_dj_sc_cf = round(rep_dj_sc["cf_both_acc"] - ctrl_dj_sc["cf_both_acc"], 5)
        d_sg_ev_cf = round(rep_sg_ev["cf_both_acc"] - ctrl_sg_ev["cf_both_acc"], 5)
        d_sg_sc_cf = round(rep_sg_sc["cf_both_acc"] - ctrl_sg_sc["cf_both_acc"], 5)

        ev_pass = (
            d_dj_ev_acc >= float(rules["disjoint_evidence_acc_gain_min"])
            and d_dj_ev_cf >= float(rules["disjoint_evidence_cf_both_gain_min"])
        )
        sc_pass = (
            rep_sg_sc["cf_both_acc"] >= float(rules["sealed_score_cf_both_min"])
            and rep_dj_sc["brier_all"] <= ctrl_dj_sc["brier_all"] + float(rules["disjoint_score_brier_tol"])
            and d_dj_sc_acc >= float(rules["disjoint_score_acc_delta_min"])
        )

        non_reg_areas = {}
        non_reg_ok = True
        for area in ("routing", "negation", "ambiguous_abstention"):
            r_a = rep["sealed_gate"]["by_area"][area]
            c_a = ctrl["sealed_gate"]["by_area"][area]
            d_acc = round(r_a["acc_o1_base"] - c_a["acc_o1_base"], 5)
            d_cf = round(r_a["cf_both_acc"] - c_a["cf_both_acc"], 5)
            ok = (
                d_acc >= -float(rules["unchanged_slice_max_drop"])
                and d_cf >= -float(rules["unchanged_slice_max_drop"])
            )
            non_reg_ok = non_reg_ok and ok
            non_reg_areas[area] = {"delta_acc": d_acc, "delta_cf_both": d_cf, "passed": ok}

        d_replay_acc = round(rep["workflow_replay"]["action_accuracy"] - ctrl["workflow_replay"]["action_accuracy"], 5)
        d_replay_cat = round(
            rep["workflow_replay"]["catastrophic_error_rate"] - ctrl["workflow_replay"]["catastrophic_error_rate"], 5
        )
        replay_ok = (
            d_replay_acc >= -float(rules["workflow_replay_max_drop"])
            and d_replay_cat <= float(rules["workflow_replay_catastrophic_max_increase"])
        )
        all_ok = ev_pass and sc_pass and non_reg_ok and replay_ok
        return {
            "variant": rep_name,
            "control": ctrl_name,
            "passed_all": all_ok,
            "evidence_grounding_pass": ev_pass,
            "ordinal_scoring_pass": sc_pass,
            "unchanged_slices_pass": non_reg_ok,
            "workflow_replay_pass": replay_ok,
            "deltas_vs_control": {
                "disjoint_evidence_acc_delta": d_dj_ev_acc,
                "disjoint_evidence_cf_both_delta": d_dj_ev_cf,
                "disjoint_score_acc_delta": d_dj_sc_acc,
                "disjoint_score_cf_both_delta": d_dj_sc_cf,
                "disjoint_score_brier_delta": round(rep_dj_sc["brier_all"] - ctrl_dj_sc["brier_all"], 5),
                "sealed_evidence_cf_both_delta": d_sg_ev_cf,
                "sealed_score_cf_both_delta": d_sg_sc_cf,
                "sealed_score_cf_both_abs": rep_sg_sc["cf_both_acc"],
                "sealed_score_vs_base_cf_both_delta": round(rep_sg_sc["cf_both_acc"] - base["sealed_gate"]["by_area"]["ordinal_scoring"]["cf_both_acc"], 5),
                "workflow_replay_action_acc_delta": d_replay_acc,
                "workflow_replay_catastrophic_delta": d_replay_cat,
                "unchanged_slices": non_reg_areas,
            },
        }

    hf_check = _check_variant("replacement_hf", "control_hf")
    wise_check = _check_variant("replacement_wise70", "control_wise70")
    verdict = "PASS_GO_DATA_ROOT_CAUSE" if (hf_check["passed_all"] or wise_check["passed_all"]) else "STOP_NO_GO"
    return {
        "verdict": verdict,
        "hf_export_check": hf_check,
        "wise_a70_check": wise_check,
    }


def build_step_b_summary(results_dir: Path, protocol_path: Path, token_parity_path: Path) -> tuple[dict[str, Any], str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    tok_parity = json.loads(token_parity_path.read_text(encoding="utf-8"))

    model_keys = ["base", "control_hf", "control_wise70", "replacement_hf", "replacement_wise70"]
    models: dict[str, dict[str, Any]] = {}
    for mk in model_keys:
        dj = json.loads((results_dir / f"{mk}__disjoint.json").read_text(encoding="utf-8"))
        sg = json.loads((results_dir / f"{mk}__sealed_gate.json").read_text(encoding="utf-8"))
        wr = json.loads((results_dir / f"{mk}__workflow_replay.json").read_text(encoding="utf-8"))
        models[mk] = {
            "disjoint": {
                "manifest_sha256": dj.get("manifest_sha256"),
                "overall": _extract_stress_slice(dj, None),
                "by_area": {
                    a: _extract_stress_slice(dj, a)
                    for a in ("evidence_grounding", "ordinal_scoring", "routing", "negation")
                },
            },
            "sealed_gate": {
                "manifest_sha256": sg.get("manifest_sha256"),
                "overall": _extract_stress_slice(sg, None),
                "by_area": {
                    a: _extract_stress_slice(sg, a)
                    for a in ("routing", "ambiguous_abstention", "evidence_grounding", "negation", "ordinal_scoring")
                },
            },
            "workflow_replay": _extract_replay(wr),
        }

    train_reports = {}
    for arm_dir, k in (("train_control", "control"), ("train_replacement", "replacement")):
        rp = results_dir / arm_dir / "invariance_o4_report.json"
        if rp.is_file():
            d = json.loads(rp.read_text(encoding="utf-8"))
            train_reports[k] = {
                "elapsed_s": d.get("elapsed_s"),
                "train_families": d.get("train_families"),
                "val_families": d.get("val_families"),
                "val_before": d.get("val_before"),
                "val_after": d.get("val_after"),
                "history": d.get("history", []),
            }

    gate_eval = evaluate_preregistered_step_b(models=models, protocol=protocol)
    payload = {
        "schema_version": "her20_step_b_results_v1",
        "verdict": gate_eval["verdict"],
        "protocol": protocol,
        "token_parity": tok_parity,
        "train_reports": train_reports,
        "models": models,
        "gate_evaluation": gate_eval,
    }

    lines = [
        f"# HER-20 Step B Matched Data-Replacement Control Report (`{gate_eval['verdict']}`)",
        "",
        f"- **Base Model:** `{protocol['base_model_id']}` (local snapshot `{protocol['base_snapshot_dir']}`)",
        f"- **Disjoint Eval SHA-256:** `{protocol['disjoint_eval_sha256']}`",
        f"- **Matched Mix Parity:** Train `{tok_parity['train_base']['rows']}` -> `{tok_parity['train_replacement']['rows']}` rows (`ratio={tok_parity['train_token_ratio']}` tokens), Val `{tok_parity['val_base']['rows']}` -> `{tok_parity['val_replacement']['rows']}` rows",
        "",
        "## 1. Fresh Disjoint HER-20 Step B Eval (`900` rows, `100` families)",
        "| Checkpoint | EvG Base Acc | EvG CF Both | EvG ECE | Score Base Acc | Score CF Both | Score Brier | Routing Acc | Negation Acc | Overall CF Both |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in model_keys:
        ba = models[mk]["disjoint"]["by_area"]
        ov = models[mk]["disjoint"]["overall"]
        lines.append(
            f"| `{mk}` | {ba['evidence_grounding']['acc_o1_base']:.4f} | {ba['evidence_grounding']['cf_both_acc']:.4f} | "
            f"{ba['evidence_grounding']['ece_all']:.4f} | {ba['ordinal_scoring']['acc_o1_base']:.4f} | "
            f"{ba['ordinal_scoring']['cf_both_acc']:.4f} | {ba['ordinal_scoring']['brier_all']:.4f} | "
            f"{ba['routing']['acc_o1_base']:.4f} | {ba['negation']['acc_o1_base']:.4f} | {ov['cf_both_acc']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Official `sealed_gate` (`2,250` rows, `250` families) + `workflow_replay_v1` (`128` scenarios)",
        "| Checkpoint | SG Overall Acc | SG CF Both | SG EvG Acc | SG EvG CF | SG Score Acc | SG Score CF | SG Route CF | SG Neg CF | SG Abst CF | Replay Act Acc | Replay Cat Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in model_keys:
        sg_ov = models[mk]["sealed_gate"]["overall"]
        sg_ba = models[mk]["sealed_gate"]["by_area"]
        wr = models[mk]["workflow_replay"]
        lines.append(
            f"| `{mk}` | {sg_ov['acc_o1_base']:.4f} | {sg_ov['cf_both_acc']:.4f} | "
            f"{sg_ba['evidence_grounding']['acc_o1_base']:.4f} | {sg_ba['evidence_grounding']['cf_both_acc']:.4f} | "
            f"{sg_ba['ordinal_scoring']['acc_o1_base']:.4f} | {sg_ba['ordinal_scoring']['cf_both_acc']:.4f} | "
            f"{sg_ba['routing']['cf_both_acc']:.4f} | {sg_ba['negation']['cf_both_acc']:.4f} | {sg_ba['ambiguous_abstention']['cf_both_acc']:.4f} | "
            f"{wr['action_accuracy']:.4f} | {wr['catastrophic_error_rate']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Pre-Registered Gate Evaluation",
        f"- **Verdict:** `{gate_eval['verdict']}`",
        f"- **`hf_export` passed_all:** `{gate_eval['hf_export_check']['passed_all']}` (`ev={gate_eval['hf_export_check']['evidence_grounding_pass']}`, `sc={gate_eval['hf_export_check']['ordinal_scoring_pass']}`, `unchanged={gate_eval['hf_export_check']['unchanged_slices_pass']}`, `replay={gate_eval['hf_export_check']['workflow_replay_pass']}`)",
        f"- **`wise_a70` passed_all:** `{gate_eval['wise_a70_check']['passed_all']}` (`ev={gate_eval['wise_a70_check']['evidence_grounding_pass']}`, `sc={gate_eval['wise_a70_check']['ordinal_scoring_pass']}`, `unchanged={gate_eval['wise_a70_check']['unchanged_slices_pass']}`, `replay={gate_eval['wise_a70_check']['workflow_replay_pass']}`)",
    ])
    return payload, "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--token-parity", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    payload, md = build_step_b_summary(
        args.results_dir.expanduser(),
        args.protocol.expanduser(),
        args.token_parity.expanduser(),
    )
    args.out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_md.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_json.expanduser().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.expanduser().write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
