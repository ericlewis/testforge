#!/usr/bin/env python3
"""Generate deterministic $0 Run 2 forensic oversight audit JSON (`forensic_oversight_audit.json`)."""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_qwen4_clef_fixed1k import (  # noqa: E402
    _score_row_and_fields_detail,
    build_zero_shot_option_mapping,
    compute_matched_calibration_comparison,
    score_paired_control_vs_trained_questions,
)
from testforge.calibration.metrics import evaluate_predictions  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_rust_engine import format_systemone_question  # noqa: E402


def _load_fixed1k_rows(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _load_results_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("rt", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            rid = str(obj["run_id"])
            out[rid] = dict((obj.get("response") or {}).get("answers") or {})
    return out


def _compute_legacy_6619_calibration(
    rows: Sequence[Mapping[str, Any]],
    preds_by_rid: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Reproduce exact pre-fix `noul=None -> False` calibration metrics for discrepancy provenance."""
    probs_all: list[list[float]] = []
    targets_all: list[list[float]] = []
    qtypes_all: list[int] = []
    for row in rows:
        rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id"))
        pred_map = preds_by_rid.get(rid) or {}
        qs = row.get("questions") or {}
        exp_map = row.get("expected") or {}
        for key, qspec in qs.items():
            if key not in exp_map or key not in pred_map:
                continue
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            ans = pred_map[key]
            gold = exp_map[key]
            pmap = ans.get("probabilities") or {}
            if kind == "noul":
                p_t = float(ans.get("noul", pmap.get("true", 0.5)))
                p_f = max(0.0, min(1.0, 1.0 - p_t))
                probs_all.append([p_f, p_t])
                g_bool = bool(gold) if isinstance(gold, bool) else str(gold).strip().lower() in ("true", "yes", "1")
                targets_all.append([0.0, 1.0] if g_bool else [1.0, 0.0])
                qtypes_all.append(KIND_TO_TYPE_ID["noul"])
            elif kind == "score":
                levels = list(payload["criteria"])
                key_order = list(score_remap) if score_remap is not None else [str(i) for i in range(len(levels))]
                if isinstance(pmap, Mapping) and all(k in pmap for k in key_order):
                    vec = [max(0.0, float(pmap[k])) for k in key_order]
                elif isinstance(pmap, Mapping) and all(str(v) in pmap for v in levels):
                    vec = [max(0.0, float(pmap[str(v)])) for v in levels]
                else:
                    vec = [max(0.0, float(pmap.get(str(i), 0.0))) for i in range(len(levels))]
                tot = sum(vec)
                vec = [v / tot for v in vec] if tot > 1e-12 else [1.0 / len(levels)] * len(levels)
                gold_str = str(gold)
                if score_remap is not None and gold_str in score_remap:
                    g_idx = score_remap.index(gold_str)
                elif gold in levels:
                    g_idx = levels.index(gold)
                else:
                    str_levels = [str(v) for v in levels]
                    if gold_str in str_levels:
                        g_idx = str_levels.index(gold_str)
                    elif gold_str.isdigit() and 0 <= int(gold_str) < len(levels):
                        g_idx = int(gold_str)
                    else:
                        continue
                probs_all.append(vec)
                targets_all.append([1.0 if i == g_idx else 0.0 for i in range(len(levels))])
                qtypes_all.append(KIND_TO_TYPE_ID["score"])
            else:
                crit = payload.get("criteria") or {}
                c_keys = [str(k) for k in crit.keys()]
                if len(c_keys) < 2:
                    continue
                vec = [max(0.0, float(pmap.get(k, 0.0))) for k in c_keys]
                tot = sum(vec)
                vec = [v / tot for v in vec] if tot > 1e-12 else [1.0 / len(c_keys)] * len(c_keys)
                g_str = str(gold)
                if g_str not in c_keys:
                    continue
                probs_all.append(vec)
                targets_all.append([1.0 if k == g_str else 0.0 for k in c_keys])
                qtypes_all.append(KIND_TO_TYPE_ID["choice"])
    ev = evaluate_predictions(probs_all, targets_all, qtypes_all)
    return {
        "n_subquestions": int(ev["n_rows"]),
        "accuracy": round(float(ev["accuracy"]), 5),
        "brier": round(float(ev["brier"]), 5),
        "ece": round(float(ev["ece"]), 5),
        "soft_nll": round(float(ev["soft_nll"]), 5),
        "mean_conf": round(float(ev["mean_conf"]), 5),
    }


def _build_control_preds_from_paired_records(
    paired_records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Synthesize prediction dicts matching `_answer_from_prediction` from archived paired records."""
    preds: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for rec in paired_records:
        rid = str(rec["run_id"])
        qid = str(rec["qid"])
        qtype = str(rec["q_type"]).lower()
        cpred = rec["control_pred"]
        if qtype == "noul":
            preds[rid][qid] = {"type": "noul", "noul": 1.0 if bool(cpred) else 0.0, "value": bool(cpred)}
        else:
            preds[rid][qid] = {"type": qtype, "choice": cpred}
    return {k: dict(v) for k, v in preds.items()}


def _build_three_arm_field_accuracy(
    rows: Sequence[Mapping[str, Any]],
    before_preds: Mapping[str, Mapping[str, Any]],
    after_preds: Mapping[str, Mapping[str, Any]],
    paired_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact 3-arm (`Native Before`, `Unadapted Clef Control`, `Run 2 Trained`) field accuracy."""
    paired_by_key = {(str(r["run_id"]), str(r["qid"])): r for r in paired_records}

    native_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    control_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    trained_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    strict_native_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    strict_control_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    strict_trained_by_ds: dict[str, list[bool]] = collections.defaultdict(list)
    accepted_only_diffs: list[dict[str, Any]] = []

    acos_reviews_total = 0
    acos_exact = {"native_before": 0, "unadapted_control": 0, "run2_trained": 0}
    acos_yes = {"n": 0, "native_before": 0, "unadapted_control": 0, "run2_trained": 0}
    acos_no = {"n": 0, "native_before": 0, "unadapted_control": 0, "run2_trained": 0}

    for row in rows:
        ev = row.get("_evaluation") or {}
        rid = str(ev.get("run_id") or row.get("id"))
        ds = str(ev.get("dataset") or "unknown")
        nat_detail = _score_row_and_fields_detail(row, before_preds.get(rid) or {})
        trn_detail = _score_row_and_fields_detail(row, after_preds.get(rid) or {})
        nat_by_q = {str(f["qid"]): f for f in nat_detail["fields"]}
        trn_by_q = {str(f["qid"]): f for f in trn_detail["fields"]}

        if ds == "ACOS":
            acos_reviews_total += 1
            exact_nat = True
            exact_ctrl = True
            exact_trn = True

        for qid, nat_f in nat_by_q.items():
            gold = nat_f["gold"]
            if gold is None:
                continue
            trn_f = trn_by_q[qid]
            prec = paired_by_key[(rid, qid)]
            n_hit = bool(nat_f["hit"])
            c_hit = bool(float(prec["control_score"]) >= 0.5)
            t_hit = bool(trn_f["hit"])
            n_strict = bool(nat_f["pred"] == gold)
            c_strict = bool(prec["control_pred"] == gold)
            t_strict = bool(trn_f["pred"] == gold)
            native_by_ds[ds].append(n_hit)
            control_by_ds[ds].append(c_hit)
            trained_by_ds[ds].append(t_hit)
            strict_native_by_ds[ds].append(n_strict)
            strict_control_by_ds[ds].append(c_strict)
            strict_trained_by_ds[ds].append(t_strict)
            if (n_hit != n_strict) or (c_hit != c_strict) or (t_hit != t_strict):
                accepted_only_diffs.append(
                    {
                        "run_id": rid,
                        "qid": qid,
                        "dataset": ds,
                        "expected_gold": gold,
                        "accepted": (row.get("scoring") or {}).get("accepted"),
                        "native_pred": nat_f["pred"],
                        "control_pred": prec["control_pred"],
                        "trained_pred": trn_f["pred"],
                    }
                )

            if ds == "ACOS":
                exact_nat = exact_nat and n_hit
                exact_ctrl = exact_ctrl and c_hit
                exact_trn = exact_trn and t_hit
                bucket = acos_yes if str(gold) == "yes" else acos_no
                bucket["n"] += 1
                if n_hit:
                    bucket["native_before"] += 1
                if c_hit:
                    bucket["unadapted_control"] += 1
                if t_hit:
                    bucket["run2_trained"] += 1

        if ds == "ACOS":
            if exact_nat:
                acos_exact["native_before"] += 1
            if exact_ctrl:
                acos_exact["unadapted_control"] += 1
            if exact_trn:
                acos_exact["run2_trained"] += 1

    all_ds = sorted(native_by_ds.keys())
    ex_acos_ds = [d for d in all_ds if d != "ACOS"]

    def _pooled(ds_list: Sequence[str], arm_map: Mapping[str, Sequence[bool]]) -> dict[str, Any]:
        vals = [h for d in ds_list for h in arm_map[d]]
        n = len(vals)
        hits = sum(1 for h in vals if h)
        return {
            "n_fields": n,
            "n_correct": hits,
            "accuracy": round(hits / float(max(1, n)), 6),
        }

    def _macro(ds_list: Sequence[str], arm_map: Mapping[str, Sequence[bool]]) -> dict[str, Any]:
        ds_accs = [sum(1 for h in arm_map[d] if h) / float(len(arm_map[d])) for d in ds_list]
        return {
            "n_datasets": len(ds_list),
            "macro_accuracy": round(sum(ds_accs) / float(max(1, len(ds_accs))), 6),
        }

    nat_acos = _pooled(["ACOS"], native_by_ds)
    ctrl_acos = _pooled(["ACOS"], control_by_ds)
    trn_acos = _pooled(["ACOS"], trained_by_ds)
    pipe_gap = ctrl_acos["n_correct"] - nat_acos["n_correct"]
    train_shift = trn_acos["n_correct"] - ctrl_acos["n_correct"]
    total_acos_drop = pipe_gap + train_shift

    per_dataset: dict[str, Any] = {}
    for d in all_ds:
        n_f = len(native_by_ds[d])
        n_hits = sum(1 for x in native_by_ds[d] if x)
        c_hits = sum(1 for x in control_by_ds[d] if x)
        t_hits = sum(1 for x in trained_by_ds[d] if x)
        per_dataset[d] = {
            "n_fields": n_f,
            "native_before": {"n_correct": n_hits, "accuracy": round(n_hits / float(n_f), 6)},
            "unadapted_control": {"n_correct": c_hits, "accuracy": round(c_hits / float(n_f), 6)},
            "run2_trained": {"n_correct": t_hits, "accuracy": round(t_hits / float(n_f), 6)},
        }

    return {
        "n_gold_datasets": len(all_ds),
        "n_gold_fields_total": sum(len(v) for v in native_by_ds.values()),
        "acos": {
            "n_reviews": acos_reviews_total,
            "n_fields": nat_acos["n_fields"],
            "exact_review_matches": acos_exact,
            "native_before": nat_acos,
            "unadapted_control": ctrl_acos,
            "run2_trained": trn_acos,
            "decomposition": {
                "pipeline_gap_fields": pipe_gap,
                "pipeline_gap_share": round(abs(pipe_gap) / float(max(1, abs(total_acos_drop))), 4),
                "training_shift_fields": train_shift,
                "training_shift_share": round(abs(train_shift) / float(max(1, abs(total_acos_drop))), 4),
                "total_drop_fields": total_acos_drop,
            },
            "by_gold_label": {
                "yes": acos_yes,
                "no": acos_no,
            },
        },
        "pooled_non_acos": {
            "native_before": _pooled(ex_acos_ds, native_by_ds),
            "unadapted_control": _pooled(ex_acos_ds, control_by_ds),
            "run2_trained": _pooled(ex_acos_ds, trained_by_ds),
        },
        "dataset_balanced_macro_all_gold_datasets": {
            "native_before": _macro(all_ds, native_by_ds),
            "unadapted_control": _macro(all_ds, control_by_ds),
            "run2_trained": _macro(all_ds, trained_by_ds),
        },
        "dataset_balanced_macro_ex_acos_datasets": {
            "native_before": _macro(ex_acos_ds, native_by_ds),
            "unadapted_control": _macro(ex_acos_ds, control_by_ds),
            "run2_trained": _macro(ex_acos_ds, trained_by_ds),
        },
        "strict_expected_key_match_without_accepted": {
            "pooled_non_acos": {
                "native_before": _pooled(ex_acos_ds, strict_native_by_ds),
                "unadapted_control": _pooled(ex_acos_ds, strict_control_by_ds),
                "run2_trained": _pooled(ex_acos_ds, strict_trained_by_ds),
            },
            "dataset_balanced_macro_all_gold_datasets": {
                "native_before": _macro(all_ds, strict_native_by_ds),
                "unadapted_control": _macro(all_ds, strict_control_by_ds),
                "run2_trained": _macro(all_ds, strict_trained_by_ds),
            },
            "dataset_balanced_macro_ex_acos_datasets": {
                "native_before": _macro(ex_acos_ds, strict_native_by_ds),
                "unadapted_control": _macro(ex_acos_ds, strict_control_by_ds),
                "run2_trained": _macro(ex_acos_ds, strict_trained_by_ds),
            },
            "accepted_set_provenance_diffs": accepted_only_diffs,
        },
        "per_dataset": per_dataset,
    }


def generate_forensic_oversight_audit(
    *,
    fixed1k_path: Path,
    before_results_path: Path,
    after_results_path: Path,
    after_scorecard_path: Path,
    summary_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    rows = _load_fixed1k_rows(fixed1k_path)
    before_preds = _load_results_jsonl(before_results_path)
    after_preds = _load_results_jsonl(after_results_path)
    scorecard = json.loads(after_scorecard_path.read_text(encoding="utf-8"))
    run2_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    paired_block = scorecard["paired_control_vs_trained"]
    paired_records = paired_block["per_question_scores"]

    legacy_before = _compute_legacy_6619_calibration(rows, before_preds)
    legacy_after = _compute_legacy_6619_calibration(rows, after_preds)
    matched_cal = compute_matched_calibration_comparison(rows, before_preds, after_preds)

    # Re-score paired records with enhanced k_gt_26 uniform-1/k & dataset-balanced scorer.
    # For non-gold rows we inspect raw probabilities directly from paired records where available.
    ctrl_synth = _build_control_preds_from_paired_records(paired_records)
    # Build direct uniform-1/k audit from paired_records so exact control_prob_gold is preserved.
    gt26_recs = [r for r in paired_records if r["denominator_bucket"] == "k_gt_26"]
    uncovered_recs = [
        r
        for r in gt26_recs
        if r.get("control_prob_gold") is not None
        and int(r.get("k_options", 0)) > 0
        and abs(float(r["control_prob_gold"]) - (1.0 / float(r["k_options"]))) <= 1e-6
    ]
    covered_recs = [r for r in gt26_recs if r not in uncovered_recs]
    uncov_by_ds: dict[tuple[str, int], int] = collections.Counter(
        (str(r["dataset"]), int(r["k_options"])) for r in uncovered_recs
    )
    paired_recomputed = score_paired_control_vs_trained_questions(rows, ctrl_synth, after_preds)
    three_arm = _build_three_arm_field_accuracy(rows, before_preds, after_preds, paired_records)

    audit = {
        "schema_version": "qwen4_clef_herb_pro_v2_run2_forensic_oversight_v1",
        "code_commit_sha": run2_summary.get("code_commit_sha"),
        "evaluated_checkpoint": run2_summary.get("evaluated_checkpoint"),
        "panel_scope": run2_summary.get("panel_scope"),
        "promotion_decision": "HOLD_DO_NOT_PROMOTE",
        "paid_gpu_spend_usd": 0.0,
        "separate_native_pipeline_labeled": True,
        "calibration_audit": {
            "legacy_6619_prior_noul_null_coercion": {
                "n_subquestions": legacy_before["n_subquestions"],
                "before": legacy_before,
                "after": legacy_after,
            },
            "matched_clean_comparison": matched_cal,
        },
        "k_gt_26_uniform_control_audit": {
            "n_total_k_gt_26": len(gt26_recs),
            "control_degenerate_uniform_1_over_k": True,
            "large_option_training_gain_retracted": True,
            "retraction_reason": (
                "77 / 86 k > 26 questions use multi-token two-letter option codes lacking single-token lm_head coverage; "
                "under unadapted alpha_clef=0.0 they emit uniform 1/k probabilities and default index-0 argmax ties rather "
                "than informative LM predictions."
            ),
            "multi_token_uncovered_questions": {
                "n_questions": len(uncovered_recs),
                "control_correct": sum(1 for r in uncovered_recs if float(r["control_score"]) >= 0.5),
                "trained_correct": sum(1 for r in uncovered_recs if float(r["trained_score"]) >= 0.5),
                "by_dataset_and_k": [
                    {"dataset": ds, "k_options": k, "n_questions": cnt}
                    for (ds, k), cnt in sorted(uncov_by_ds.items())
                ],
                "question_ids": [
                    {
                        "run_id": str(r["run_id"]),
                        "qid": str(r["qid"]),
                        "dataset": str(r["dataset"]),
                        "k_options": int(r["k_options"]),
                        "control_prob_gold": float(r["control_prob_gold"]),
                        "expected_uniform_1_over_k": round(1.0 / float(r["k_options"]), 12),
                    }
                    for r in uncovered_recs
                ],
            },
            "single_token_covered_questions": {
                "n_questions": len(covered_recs),
                "control_correct": sum(1 for r in covered_recs if float(r["control_score"]) >= 0.5),
                "trained_correct": sum(1 for r in covered_recs if float(r["trained_score"]) >= 0.5),
                "datasets": sorted({str(r["dataset"]) for r in covered_recs}),
            },
            "paired_dataset_balanced_field_accuracy": paired_recomputed["dataset_balanced_field_accuracy"],
        },
        "three_arm_field_accuracy": three_arm,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate $0 Run 2 forensic oversight audit JSON.")
    bucket_root = Path.home() / "bucket"
    parser.add_argument(
        "--fixed1k",
        type=Path,
        default=bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz",
    )
    parser.add_argument(
        "--before-results",
        type=Path,
        default=bucket_root / "receipts" / "herb_pro_v2_run2" / "eval" / "before_fixed1k" / "results.jsonl",
    )
    parser.add_argument(
        "--after-results",
        type=Path,
        default=bucket_root / "receipts" / "herb_pro_v2_run2" / "eval" / "after_fixed1k" / "results.jsonl",
    )
    parser.add_argument(
        "--after-scorecard",
        type=Path,
        default=bucket_root / "receipts" / "herb_pro_v2_run2" / "eval" / "after_scorecard.json",
    )
    parser.add_argument(
        "--run2-summary",
        type=Path,
        default=_REPO_ROOT / "receipts" / "herb_pro_v2_run2" / "fixed1k_run2_summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "receipts" / "herb_pro_v2_run2" / "forensic_oversight_audit.json",
    )
    args = parser.parse_args()
    audit = generate_forensic_oversight_audit(
        fixed1k_path=args.fixed1k,
        before_results_path=args.before_results,
        after_results_path=args.after_results,
        after_scorecard_path=args.after_scorecard,
        summary_path=args.run2_summary,
        output_path=args.output,
    )
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")
    cal_slices = audit["calibration_audit"]["matched_clean_comparison"]["slices"]
    for name in ("overall", "acos_only", "non_acos", "k_le_26", "k_le_26_non_acos", "k_gt_26"):
        sl = cal_slices[name]
        print(f"cal[{name}] n={sl['n_matched']} before={sl['before']['acc' if 'acc' in sl['before'] else 'accuracy']} after={sl['after']['accuracy']}")


if __name__ == "__main__":
    main()
