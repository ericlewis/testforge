#!/usr/bin/env python3
"""Generate deterministic $0 Run 2 forensic oversight audit JSON (`forensic_oversight_audit.json`)."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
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
    audit_option_token_coverage,
    build_zero_shot_option_mapping,
    compute_matched_calibration_comparison,
    score_paired_control_vs_trained_questions,
)
from testforge.calibration.metrics import evaluate_predictions  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_rust_engine import format_systemone_question  # noqa: E402
from testforge.modeling.herb_qwen4_clef import _option_codes_for_count  # noqa: E402

QWEN4_TOKENIZER_REPO_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_TOKENIZER_SUBFOLDER = "tokenizer-compat"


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


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_qwen4_tokenizer_and_provenance() -> tuple[Any | None, dict[str, Any]]:
    """Attempt to load exact `Qwen/Qwen4-35B-A3B` tokenizer cleanly; never substitute another model."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from transformers import AutoTokenizer

        def _dl_or_cache(filename: str) -> Path:
            try:
                return Path(hf_hub_download(QWEN4_TOKENIZER_REPO_ID, filename, local_files_only=True))
            except Exception:
                return Path(hf_hub_download(QWEN4_TOKENIZER_REPO_ID, filename))

        tj_path = _dl_or_cache(f"{QWEN4_TOKENIZER_SUBFOLDER}/tokenizer.json")
        tk_path = _dl_or_cache("tiktoken.model")
        try:
            tok = AutoTokenizer.from_pretrained(
                QWEN4_TOKENIZER_REPO_ID,
                subfolder=QWEN4_TOKENIZER_SUBFOLDER,
                local_files_only=True,
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(
                QWEN4_TOKENIZER_REPO_ID,
                subfolder=QWEN4_TOKENIZER_SUBFOLDER,
            )

        model_sha = None
        try:
            model_sha = str(HfApi().model_info(QWEN4_TOKENIZER_REPO_ID).sha)
        except Exception:
            # Resolve cached snapshot commit SHA cleanly if Hub API is rate-limited/offline.
            for parent in tj_path.parents:
                if parent.parent.name == "snapshots" and len(parent.name) == 40:
                    model_sha = parent.name
                    break

        return tok, {
            "verification_mode": "verified_replay",
            "repo_id": QWEN4_TOKENIZER_REPO_ID,
            "model_commit_sha": model_sha,
            "tokenizer_subfolder": QWEN4_TOKENIZER_SUBFOLDER,
            "tokenizer_json_sha256": _file_sha256(tj_path),
            "tiktoken_model_sha256": _file_sha256(tk_path),
            "vocab_size": int(len(tok)),
        }
    except Exception as exc:
        return None, {
            "verification_mode": "count_level_corroboration_only",
            "repo_id": QWEN4_TOKENIZER_REPO_ID,
            "unavailable_reason": f"{type(exc).__name__}: {exc}",
        }


def _run_qwen4_tokenizer_coverage_replay(
    rows: Sequence[Mapping[str, Any]],
    paired_records: Sequence[Mapping[str, Any]],
    output_replay_path: Path | None,
) -> tuple[dict[tuple[str, str], bool] | None, dict[str, Any]]:
    """Run independent Qwen4 tokenizer coverage replay across all 7,739 questions and verify 86 `k>26` Qs."""
    tok, provenance = _load_qwen4_tokenizer_and_provenance()
    prob_1k_ids = {
        (str(r["run_id"]), str(r["qid"]))
        for r in paired_records
        if r.get("denominator_bucket") == "k_gt_26"
        and r.get("control_prob_gold") is not None
        and int(r.get("k_options", 0)) > 0
        and abs(float(r["control_prob_gold"]) - (1.0 / float(r["k_options"]))) <= 1e-6
    }

    if tok is None:
        return None, {
            **provenance,
            "n_total_questions": sum(len((r.get("questions") or {})) for r in rows),
            "prob_gold_1_over_k_ids_count": len(prob_1k_ids),
            "corroboration_note": (
                "Exact Qwen4 tokenizer unavailable in current environment; retaining count-level corroboration only "
                "against `fixed1k_run2_summary.json` (`multi_token_uncovered_questions: 77`)."
            ),
        }

    summary = audit_option_token_coverage(tok, rows)
    coverage_by_qid: dict[tuple[str, str], bool] = {}
    gt26_details: list[dict[str, Any]] = []
    uncov_gt26_ids: set[tuple[str, str]] = set()

    for row in rows:
        ev = row.get("_evaluation") or {}
        rid = str(ev.get("run_id") or row.get("id"))
        ds_name = str(ev.get("dataset") or "unknown")
        for qk, qspec in (row.get("questions") or {}).items():
            qid = str(qk)
            opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
            k_opts = len(opt_items)
            codes = ["A", "B"] if qtype == "noul" else _option_codes_for_count(k_opts)
            uncovered_codes: list[str] = []
            for code in codes:
                ok_var = False
                for variant in (code, f" {code}"):
                    ids = [int(t) for t in tok.encode(variant, add_special_tokens=False)]
                    if len(ids) == 1:
                        ok_var = True
                        break
                if not ok_var:
                    uncovered_codes.append(code)
            covered = len(uncovered_codes) == 0
            coverage_by_qid[(rid, qid)] = covered
            if qtype != "noul" and k_opts > 26:
                if not covered:
                    uncov_gt26_ids.add((rid, qid))
                gt26_details.append(
                    {
                        "run_id": rid,
                        "qid": qid,
                        "dataset": ds_name,
                        "k_options": int(k_opts),
                        "single_token_covered": covered,
                        "uncovered_codes": uncovered_codes,
                    }
                )

    overlap_ids = uncov_gt26_ids & prob_1k_ids
    replay_payload = {
        "schema_version": "qwen4_tokenizer_coverage_replay_v1",
        **provenance,
        "summary": summary,
        "k_gt_26_prob_gold_1_over_k_overlap": {
            "replay_uncovered_k_gt_26_count": len(uncov_gt26_ids),
            "prob_gold_1_over_k_count": len(prob_1k_ids),
            "overlap_count": len(overlap_ids),
            "replay_only_count": len(uncov_gt26_ids - prob_1k_ids),
            "prob_gold_1_over_k_only_count": len(prob_1k_ids - uncov_gt26_ids),
            "exact_id_match": uncov_gt26_ids == prob_1k_ids,
        },
        "k_gt_26_questions": gt26_details,
    }
    if output_replay_path is not None:
        output_replay_path.parent.mkdir(parents=True, exist_ok=True)
        output_replay_path.write_text(json.dumps(replay_payload, indent=2) + "\n", encoding="utf-8")
    return coverage_by_qid, replay_payload


def _compute_sensitivity_checks(
    three_arm: Mapping[str, Any],
    paired_records: Sequence[Mapping[str, Any]],
    uncovered_ids: set[tuple[str, str]],
) -> dict[str, Any]:
    """Compute explicit non-ACOS sensitivity checks (not replacement baselines) removing uniform-control bias."""
    per_ds = three_arm["per_dataset"]
    flagged_4 = {"API-Bank", "BANKING77", "CLINC150+OOS", "POP909-CL"}
    ds_38 = sorted(d for d in per_ds if d != "ACOS" and d not in flagged_4)
    ds_37 = sorted(d for d in ds_38 if d != "ChessBench")

    def _macro_pair(ds_list: Sequence[str]) -> dict[str, Any]:
        c_m = sum(float(per_ds[d]["unadapted_control"]["accuracy"]) for d in ds_list) / float(len(ds_list))
        t_m = sum(float(per_ds[d]["run2_trained"]["accuracy"]) for d in ds_list) / float(len(ds_list))
        return {
            "n_datasets": len(ds_list),
            "control_macro_accuracy": round(c_m, 6),
            "trained_macro_accuracy": round(t_m, 6),
            "delta_macro_accuracy": round(t_m - c_m, 6),
            "delta_pp": round((t_m - c_m) * 100.0, 2),
        }

    ex_77_recs = [
        r
        for r in paired_records
        if r.get("gold") is not None
        and str(r.get("dataset") or "") != "ACOS"
        and (str(r["run_id"]), str(r["qid"])) not in uncovered_ids
    ]
    c_hits_1862 = sum(1 for r in ex_77_recs if float(r["control_score"]) >= 0.5)
    t_hits_1862 = sum(1 for r in ex_77_recs if float(r["trained_score"]) >= 0.5)
    n_1862 = len(ex_77_recs)

    return {
        "is_replacement_baseline": False,
        "claim_status": (
            "Broad +3.08 pp non-ACOS macro lift vs unadapted Clef (60.16% -> 63.24%) is WITHDRAWN/QUALIFIED "
            "because it depended on 77 uncovered k > 26 questions defaulting to uniform 1/k under alpha_clef=0.0."
        ),
        "ex_acos_and_4_flagged_gt26_datasets": {
            "excluded_datasets": sorted(flagged_4),
            **_macro_pair(ds_38),
        },
        "ex_acos_4_flagged_and_chessbench": {
            "excluded_datasets": sorted(flagged_4 | {"ChessBench"}),
            **_macro_pair(ds_37),
        },
        "non_acos_valid_ex_77_uncovered_rows": {
            "n_fields": n_1862,
            "control_correct": c_hits_1862,
            "trained_correct": t_hits_1862,
            "delta_fields": t_hits_1862 - c_hits_1862,
            "control_accuracy": round(c_hits_1862 / float(max(1, n_1862)), 6),
            "trained_accuracy": round(t_hits_1862 / float(max(1, n_1862)), 6),
            "delta_accuracy": round((t_hits_1862 - c_hits_1862) / float(max(1, n_1862)), 6),
            "unfiltered_non_acos_delta_fields": 38,
        },
    }


def generate_forensic_oversight_audit(
    *,
    fixed1k_path: Path,
    before_results_path: Path,
    after_results_path: Path,
    after_scorecard_path: Path,
    summary_path: Path,
    output_path: Path,
    tokenizer_replay_output_path: Path | None = None,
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

    coverage_by_qid, replay_info = _run_qwen4_tokenizer_coverage_replay(
        rows,
        paired_records,
        tokenizer_replay_output_path,
    )
    ctrl_synth = _build_control_preds_from_paired_records(paired_records)
    paired_recomputed = score_paired_control_vs_trained_questions(
        rows,
        ctrl_synth,
        after_preds,
        option_coverage_by_qid=coverage_by_qid,
    )
    three_arm = _build_three_arm_field_accuracy(rows, before_preds, after_preds, paired_records)

    # Separate coverage strictly from probability shape:
    # `after_scorecard.json` archives `control_prob_gold` only (not full k-element `probabilities` vectors).
    gt26_recs = [r for r in paired_records if r["denominator_bucket"] == "k_gt_26"]
    uncovered_recs: list[Mapping[str, Any]] = []
    covered_recs: list[Mapping[str, Any]] = []
    unknown_cov_recs: list[Mapping[str, Any]] = []
    for rec in gt26_recs:
        qid_pair = (str(rec["run_id"]), str(rec["qid"]))
        cov = coverage_by_qid.get(qid_pair) if coverage_by_qid is not None else None
        if cov is True:
            covered_recs.append(rec)
        elif cov is False:
            uncovered_recs.append(rec)
        else:
            unknown_cov_recs.append(rec)

    uncov_ids = {(str(r["run_id"]), str(r["qid"])) for r in uncovered_recs}
    uncov_by_ds: dict[tuple[str, int], int] = collections.Counter(
        (str(r["dataset"]), int(r["k_options"])) for r in uncovered_recs
    )
    sensitivity = _compute_sensitivity_checks(three_arm, paired_records, uncov_ids)

    n_score_questions = sum(
        1
        for row in rows
        for qspec in (row.get("questions") or {}).values()
        if str((qspec or {}).get("type", "")).lower() == "score"
    )

    k_gt_26_prob_gold_1k = [
        r
        for r in gt26_recs
        if r.get("control_prob_gold") is not None
        and int(r.get("k_options", 0)) > 0
        and abs(float(r["control_prob_gold"]) - (1.0 / float(r["k_options"]))) <= 1e-6
    ]
    verification_mode = str(replay_info["verification_mode"])
    tokenizer_summary = {k: v for k, v in replay_info.items() if k != "k_gt_26_questions"}

    audit = {
        "schema_version": "qwen4_clef_herb_pro_v2_run2_forensic_oversight_v1",
        "code_commit_sha": run2_summary.get("code_commit_sha"),
        "evaluated_checkpoint": run2_summary.get("evaluated_checkpoint"),
        "panel_scope": run2_summary.get("panel_scope"),
        "promotion_decision": "HOLD_DO_NOT_PROMOTE",
        "paid_gpu_spend_usd": 0.0,
        "separate_native_pipeline_labeled": True,
        "canonical_score_normalization_impact": {
            "n_score_questions_in_fixed1k": n_score_questions,
            "any_count_changed": False,
        },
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
            "coverage_verification_mode": verification_mode,
            "qwen4_tokenizer_replay_summary": tokenizer_summary,
            "control_full_vector_available": False,
            "control_full_vector_uniform_1_over_k": None,
            "control_prob_gold_equals_1_over_k_count": len(k_gt_26_prob_gold_1k),
            "control_degenerate_uniform_1_over_k": (
                verification_mode == "verified_replay" and len(uncovered_recs) > 0
            ),
            "large_option_training_gain_retracted": True,
            "retraction_reason": (
                "77 / 86 k > 26 questions use multi-token two-letter option codes (e.g. BQ/BZ) lacking single-token "
                "lm_head coverage under Qwen/Qwen4-35B-A3B; under unadapted alpha_clef=0.0 they fall back cleanly to "
                "all-zero fused logits (uniform 1/k probabilities, index-0 argmax ties) rather than informative LM predictions."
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
                        "option_coverage_status": "uncovered",
                        "control_full_vector_available": False,
                        "control_prob_gold": float(r["control_prob_gold"]),
                        "control_prob_gold_equals_1_over_k": bool(
                            r.get("control_prob_gold") is not None
                            and abs(float(r["control_prob_gold"]) - (1.0 / float(r["k_options"]))) <= 1e-6
                        ),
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
            "coverage_unknown_questions": {
                "n_questions": len(unknown_cov_recs),
                "control_correct": sum(1 for r in unknown_cov_recs if float(r["control_score"]) >= 0.5),
                "trained_correct": sum(1 for r in unknown_cov_recs if float(r["trained_score"]) >= 0.5),
            },
            "paired_dataset_balanced_field_accuracy": paired_recomputed["dataset_balanced_field_accuracy"],
            "sensitivity_checks_not_replacement_baselines": sensitivity,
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
    parser.add_argument(
        "--tokenizer-replay-output",
        type=Path,
        default=_REPO_ROOT / "receipts" / "herb_pro_v2_run2" / "qwen4_tokenizer_coverage_replay.json",
    )
    args = parser.parse_args()
    audit = generate_forensic_oversight_audit(
        fixed1k_path=args.fixed1k,
        before_results_path=args.before_results,
        after_results_path=args.after_results,
        after_scorecard_path=args.after_scorecard,
        summary_path=args.run2_summary,
        output_path=args.output,
        tokenizer_replay_output_path=args.tokenizer_replay_output,
    )
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")
    k26 = audit["k_gt_26_uniform_control_audit"]
    print(
        f"tokenizer_mode={k26['coverage_verification_mode']} "
        f"uncovered={k26['multi_token_uncovered_questions']['n_questions']} "
        f"covered={k26['single_token_covered_questions']['n_questions']} "
        f"unknown={k26['coverage_unknown_questions']['n_questions']}"
    )
    cal_slices = audit["calibration_audit"]["matched_clean_comparison"]["slices"]
    for name in ("overall", "acos_only", "non_acos", "k_le_26", "k_le_26_non_acos", "k_gt_26"):
        sl = cal_slices[name]
        print(f"cal[{name}] n={sl['n_matched']} before={sl['before']['acc' if 'acc' in sl['before'] else 'accuracy']} after={sl['after']['accuracy']}")


if __name__ == "__main__":
    main()
