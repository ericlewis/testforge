"""Offline Teacher Calibration & Cardinality-Aware Distillation Audit (Ablation C1).

Compares teacher, gold, 50:50 blends, Crivo temperature scaling (tau=2 on K>2),
flat 60% confidence cutoffs, and cardinality-normalized gates across menu sizes K
and action classes (including rare-class recall, NLL, Brier, and ECE).

Supports both:
  1. Cached NLI parquets (`nli_288_calibration.parquet`, `nli_144_confirmation.parquet`)
  2. Cached routing continuation parquets (`routing_cal.parquet`) across K=2, 4, 6.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.calibration.metrics import compute_debiased_ece, compute_ece
from testforge.core.types import brier_score, entropy, kl_divergence, softmax_np


@dataclass(frozen=True)
class OfflineDistillQuestion:
    row_id: str
    qid: str
    family: str
    mechanism: str
    action_class: str
    cardinality_k: int
    opt_ids: tuple[str, ...]
    gold_probs: np.ndarray
    gold_idx: int
    teacher_probs: np.ndarray
    teacher_logits: np.ndarray


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _extract_aligned_vec(spec: Any, opt_ids: Sequence[str], *, is_logits: bool = False) -> np.ndarray | None:
    if isinstance(spec, Mapping):
        if not is_logits and isinstance(spec.get("probabilities"), Mapping):
            spec = spec["probabilities"]
        elif is_logits and isinstance(spec.get("logits"), Mapping):
            spec = spec["logits"]
    if isinstance(spec, Mapping):
        vals: list[float] = []
        for idx, oid in enumerate(opt_ids):
            if oid in spec:
                vals.append(float(spec[oid]))
            elif str(idx) in spec:
                vals.append(float(spec[str(idx)]))
            else:
                return None
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) != len(opt_ids):
            return None
        vals = [float(x) for x in spec]
    else:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    if is_logits:
        return arr - float(np.mean(arr))
    arr = np.maximum(arr, 0.0)
    tot = float(arr.sum())
    if tot <= 1e-12:
        return None
    return arr / tot


def load_offline_distill_questions(
    parquet_path: str | Path,
    *,
    teacher_probs_col: str = "teacher_probs",
    teacher_logits_col: str = "teacher_logits",
) -> tuple[list[OfflineDistillQuestion], int]:
    """Loads every question with a valid teacher distribution from a cached Tern parquet."""
    import pyarrow.parquet as pq

    rows = pq.read_table(str(parquet_path)).to_pylist()
    out: list[OfflineDistillQuestion] = []
    skipped = 0
    for row in rows:
        q_dict = _maybe_json(row.get("questions"))
        g_dict = _maybe_json(row.get("gold"))
        tp_dict = _maybe_json(row.get(teacher_probs_col))
        tl_dict = _maybe_json(row.get(teacher_logits_col)) if teacher_logits_col in row else None
        if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping) or not isinstance(tp_dict, Mapping):
            skipped += 1
            continue
        fam = str(row.get("source_family") or row.get("workflow") or row.get("source") or "unknown")
        mech = str(row.get("mechanism") or "unknown")
        rid = str(row.get("id") or "")

        for qid, qspec in q_dict.items():
            if not isinstance(qspec, Mapping) or qid not in g_dict or qid not in tp_dict:
                skipped += 1
                continue
            crit = qspec.get("criteria")
            if isinstance(crit, Mapping):
                opt_ids = tuple(str(k) for k in crit.keys())
            elif isinstance(crit, Sequence):
                opt_ids = tuple(str(i) for i in range(len(crit)))
            else:
                skipped += 1
                continue
            k = len(opt_ids)
            if k < 2:
                skipped += 1
                continue
            y = _extract_aligned_vec(g_dict[qid], opt_ids, is_logits=False)
            p_t = _extract_aligned_vec(tp_dict[qid], opt_ids, is_logits=False)
            if y is None or p_t is None:
                skipped += 1
                continue
            l_t = (
                _extract_aligned_vec(tl_dict[qid], opt_ids, is_logits=True)
                if isinstance(tl_dict, Mapping) and qid in tl_dict
                else None
            )
            if l_t is None:
                l_t = np.log(np.maximum(p_t, 1e-12))
                l_t = l_t - float(np.mean(l_t))

            gold_idx = int(np.argmax(y))
            act_label = str(g_dict[qid].get("choice") or opt_ids[gold_idx])
            out.append(
                OfflineDistillQuestion(
                    row_id=rid,
                    qid=str(qid),
                    family=fam,
                    mechanism=mech,
                    action_class=act_label,
                    cardinality_k=k,
                    opt_ids=opt_ids,
                    gold_probs=y,
                    gold_idx=gold_idx,
                    teacher_probs=p_t,
                    teacher_logits=l_t,
                )
            )
    return out, skipped


def normalized_excess_confidence(probs: np.ndarray) -> float:
    """Cardinality-normalized excess above uniform (0 = uniform 1/K, 1 = one-hot)."""
    k = len(probs)
    if k <= 1:
        return 1.0
    p_max = float(np.max(probs))
    return float((p_max - (1.0 / k)) / (1.0 - (1.0 / k)))


def normalized_entropy_skill(probs: np.ndarray) -> float:
    """1 - H(p)/log(K), invariant to menu size K (0 = uniform, 1 = certain)."""
    k = len(probs)
    if k <= 1:
        return 1.0
    return float(max(0.0, 1.0 - entropy(probs.tolist()) / math.log(float(k))))


def score_distribution_slice(
    items: Sequence[OfflineDistillQuestion],
    pred_vecs: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Computes NLL, uniform-normalized NLL ratio, Brier, accuracy, ECE, and rare-class recall."""
    n = len(items)
    if n == 0:
        return {"n": 0}
    nlls: list[float] = []
    norm_nlls: list[float] = []
    briers: list[float] = []
    accs: list[float] = []
    confs: list[float] = []
    class_hits: dict[str, list[float]] = {}

    for it, p_raw in zip(items, pred_vecs):
        p = np.maximum(np.asarray(p_raw, dtype=np.float64), 1e-12)
        p /= float(p.sum())
        pred_i = int(np.argmax(p))
        hit = 1.0 if pred_i == it.gold_idx else 0.0
        nll = kl_divergence(it.gold_probs.tolist(), p.tolist())
        k = float(it.cardinality_k)
        nlls.append(nll)
        norm_nlls.append(nll / max(math.log(k), 1e-12))
        briers.append(brier_score(p.tolist(), it.gold_probs.tolist()))
        accs.append(hit)
        confs.append(float(p[pred_i]))
        class_hits.setdefault(it.action_class, []).append(hit)

    acc_mean = float(np.mean(accs))
    k_mean = float(np.mean([it.cardinality_k for it in items]))
    chance = 1.0 / max(2.0, k_mean)
    acc_lift = (acc_mean - chance) / max(1e-9, 1.0 - chance)

    per_class_rec = {cls: round(float(np.mean(v)), 5) for cls, v in sorted(class_hits.items())}
    per_class_cnt = {cls: len(v) for cls, v in sorted(class_hits.items())}
    # Identify rare classes (strictly smallest count <= median) and report minimum class recall
    min_cnt = min(per_class_cnt.values())
    rare_recalls = [per_class_rec[c] for c, cnt in per_class_cnt.items() if cnt <= max(min_cnt, int(0.35 * n))]
    rare_recall_mean = float(np.mean(rare_recalls)) if rare_recalls else min(per_class_rec.values())

    confs_arr = np.asarray(confs, dtype=np.float64)
    accs_arr = np.asarray(accs, dtype=np.float64)
    return {
        "n": n,
        "acc": round(acc_mean, 5),
        "chance_normalized_lift": round(acc_lift, 5),
        "log_loss_nll": round(float(np.mean(nlls)), 5),
        "kl_skill_vs_uniform": round(1.0 - float(np.mean(norm_nlls)), 5),
        "brier": round(float(np.mean(briers)), 5),
        "ece": round(compute_ece(confs_arr, accs_arr), 5),
        "debiased_ece": round(compute_debiased_ece(confs_arr, accs_arr), 5),
        "min_class_recall": round(min(per_class_rec.values()), 5),
        "rare_class_recall": round(rare_recall_mean, 5),
        "per_class_recall": per_class_rec,
        "per_class_support": per_class_cnt,
    }


def _policy_prediction(
    it: OfflineDistillQuestion,
    policy: str,
    *,
    gold_fallback_smooth: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Maps a distillation policy to effective probability target and whether teacher was used."""
    k = it.cardinality_k
    p_t = it.teacher_probs
    y_g = it.gold_probs
    if gold_fallback_smooth > 0.0:
        eps = float(gold_fallback_smooth)
        y_smooth = (1.0 - eps) * y_g + (eps / float(k))
    else:
        y_smooth = y_g

    if policy == "uniform_baseline":
        return np.full((k,), 1.0 / float(k), dtype=np.float64), False
    if policy == "teacher_only":
        return p_t, True
    if policy == "teacher_tau2_gt2":
        if k > 2:
            return softmax_np(it.teacher_logits / 2.0), True
        return p_t, True
    if policy == "gold_eps05":
        return (0.95 * y_g + 0.05 / float(k)), False
    if policy == "blend_50_50":
        return (0.5 * y_g + 0.5 * p_t), True
    if policy == "blend_tau2_gt2":
        pt_eff = softmax_np(it.teacher_logits / 2.0) if k > 2 else p_t
        return (0.5 * y_g + 0.5 * pt_eff), True
    if policy == "flat_60_cutoff":
        use_t = float(np.max(p_t)) >= 0.60
        return ((0.5 * y_g + 0.5 * p_t) if use_t else y_smooth), use_t
    if policy == "norm_kl_gate":
        # Cardinality-normalized entropy/excess gate (equivalent excess above 1/K across K=2..20+)
        use_t = normalized_excess_confidence(p_t) >= 0.35 or normalized_entropy_skill(p_t) >= 0.25
        return ((0.5 * y_g + 0.5 * p_t) if use_t else y_smooth), use_t
    raise ValueError(f"Unknown offline policy: {policy}")


def run_offline_distillation_audit(
    parquet_paths: Sequence[str | Path],
    *,
    teacher_probs_col: str = "teacher_probs",
    teacher_logits_col: str = "teacher_logits",
    min_lift: float = 0.40,
    min_kl_skill: float = 0.10,
    min_class_recall: float = 0.50,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Runs complete C1 offline stratification across K, action classes, and family qualification."""
    all_items: list[OfflineDistillQuestion] = []
    skipped_total = 0
    for p in parquet_paths:
        items, sk = load_offline_distill_questions(
            p,
            teacher_probs_col=teacher_probs_col,
            teacher_logits_col=teacher_logits_col,
        )
        all_items.extend(items)
        skipped_total += sk

    policies = (
        "uniform_baseline",
        "teacher_only",
        "teacher_tau2_gt2",
        "gold_eps05",
        "blend_50_50",
        "blend_tau2_gt2",
        "flat_60_cutoff",
        "norm_kl_gate",
    )

    overall_policies: dict[str, Any] = {}
    for pol in policies:
        preds_flags = [_policy_prediction(it, pol, gold_fallback_smooth=0.05) for it in all_items]
        vecs = [pf[0] for pf in preds_flags]
        used_t = [1.0 if pf[1] else 0.0 for pf in preds_flags]
        stats = score_distribution_slice(all_items, vecs)
        stats["teacher_coverage"] = round(float(np.mean(used_t)) if used_t else 0.0, 5)
        overall_policies[pol] = stats

    # Stratify by menu cardinality K
    ks = sorted({it.cardinality_k for it in all_items})
    by_k: dict[str, Any] = {}
    for k in ks:
        sub = [it for it in all_items if it.cardinality_k == k]
        k_res: dict[str, Any] = {}
        for pol in ("teacher_only", "teacher_tau2_gt2", "gold_eps05", "blend_50_50", "flat_60_cutoff", "norm_kl_gate"):
            pfs = [_policy_prediction(it, pol, gold_fallback_smooth=0.05) for it in sub]
            st = score_distribution_slice(sub, [pf[0] for pf in pfs])
            st["teacher_coverage"] = round(float(np.mean([1.0 if pf[1] else 0.0 for pf in pfs])), 5)
            k_res[pol] = st
        by_k[f"K={k}"] = k_res

    # Stratify teacher performance by gold action class
    actions = sorted({it.action_class for it in all_items})
    by_action: dict[str, Any] = {}
    for act in actions:
        sub = [it for it in all_items if it.action_class == act]
        t_vecs = [it.teacher_probs for it in sub]
        b_vecs = [0.5 * it.gold_probs + 0.5 * it.teacher_probs for it in sub]
        by_action[act] = {
            "support": len(sub),
            "teacher_only": score_distribution_slice(sub, t_vecs),
            "blend_50_50": score_distribution_slice(sub, b_vecs),
        }

    # Family qualification table for Arm C
    families = sorted({it.family for it in all_items})
    family_audit: dict[str, Any] = {}
    qualified_families: list[str] = []
    disqualified_families: list[str] = []
    for fam in families:
        sub = [it for it in all_items if it.family == fam]
        st = score_distribution_slice(sub, [it.teacher_probs for it in sub])
        # Also evaluate per-K rare class & lift inside the family
        per_k_fam: dict[str, Any] = {}
        for k in sorted({it.cardinality_k for it in sub}):
            sub_k = [it for it in sub if it.cardinality_k == k]
            per_k_fam[f"K={k}"] = score_distribution_slice(sub_k, [it.teacher_probs for it in sub_k])

        passes = (
            st.get("chance_normalized_lift", 0.0) >= min_lift
            and st.get("kl_skill_vs_uniform", -1.0) >= min_kl_skill
            and st.get("min_class_recall", 0.0) >= min_class_recall
        )
        family_audit[fam] = {
            "qualified_arm_c": bool(passes),
            "summary": st,
            "by_k": per_k_fam,
        }
        if passes:
            qualified_families.append(fam)
        else:
            disqualified_families.append(fam)

    report = {
        "total_questions": len(all_items),
        "skipped_questions": skipped_total,
        "qualification_thresholds": {
            "min_chance_normalized_lift": min_lift,
            "min_kl_skill_vs_uniform": min_kl_skill,
            "min_class_recall": min_class_recall,
        },
        "overall_by_policy": overall_policies,
        "by_cardinality_k": by_k,
        "by_action_class": by_action,
        "qualified_families": qualified_families,
        "disqualified_families": disqualified_families,
        "family_audit": family_audit,
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def apply_c1_qualification_to_parquet(
    in_parquet: str | Path,
    audit_json_or_dict: str | Path | Mapping[str, Any],
    out_parquet: str | Path,
    *,
    teacher_probs_col: str = "teacher_probs",
) -> dict[str, int]:
    """Keeps cached `teacher_probs` only for C1-qualified families; clears disqualified rows to gold fallback."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if isinstance(audit_json_or_dict, (str, Path)):
        audit = json.loads(Path(audit_json_or_dict).read_text(encoding="utf-8"))
    else:
        audit = dict(audit_json_or_dict)
    qualified = set(str(x) for x in audit.get("qualified_families", []))

    rows = pq.read_table(str(in_parquet)).to_pylist()
    out_rows: list[dict[str, Any]] = []
    kept = 0
    cleared = 0
    for r in rows:
        nr = dict(r)
        fam = str(r.get("source_family") or r.get("workflow") or r.get("source") or "unknown")
        if fam in qualified and r.get(teacher_probs_col) is not None:
            kept += 1
        else:
            nr[teacher_probs_col] = None
            cleared += 1
        out_rows.append(nr)

    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(out_rows[0].keys()) if out_rows else []
    pq.write_table(pa.table({k: [r.get(k) for r in out_rows] for k in keys}), str(out_p))
    return {"total_rows": len(out_rows), "teacher_retained_rows": kept, "gold_fallback_rows": cleared}
