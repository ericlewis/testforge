#!/usr/bin/env python3
"""Fit and OOD-validate 6-parameter `(cal_a, cal_b)` thermometer calibration for HerbEmbeddingGemma2.

Mandatory scientific guardrails (Track 1A `775ad8df` / HER-28 contract):
1. Fits in FP64 strictly on raw uncalibrated logits (`apply_calibration=False`) from the BF16 model.
2. Enforces monotone non-sharpening `cal_a[1] >= 0.0` (`T >= 1.0`) on ordinal `score` via
   `LogCardinalityTemperatureCalibrator.fit(..., non_sharpening_types=(1,))`, preventing small-sample
   temperature inversion (`T < 1`) from blowing up OOD NLL.
3. Aligns gold targets strictly by canonical `opt_keys` returned from `prepare_eg2_decision_batch`
   (matching EG2 canonical `noul` `["false", "true"]` ordering).
4. Verifies strict 0-overlap against blocked confirmation/sealed manifests (`cert_suite_v2_confirm`).
5. Evaluates raw vs fitted calibration on held-out OOD validation splits across primitives and
   modalities; mutates `herb_eg2_config.json` ONLY when `--write-config` is passed AND every
   retained primitive clears the OOD NLL + Brier non-regression gate.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fit_mm_calibration import (  # noqa: E402
    _maybe_json,
    _stable_group_is_fit,
    build_audio_splits,
    build_omni_av_splits,
    build_vision_splits,
)
from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator  # noqa: E402
from testforge.calibration.metrics import evaluate_predictions  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID, softmax_np  # noqa: E402
from testforge.eval.di_herb_eg2_engine import resolve_eg2_processor, resolve_eg2_processor_source  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    HerbEmbeddingGemma2,
    load_eg2_checkpoint,
    move_model_inputs,
    prepare_eg2_decision_batch,
)

DEFAULT_FIT_PARQUET = "v11_ood_cal.parquet"
DEFAULT_TEXT_OOD_VAL_PARQUETS: tuple[str, ...] = (
    "v11_val_balanced.parquet",
    "amber_gold_val.parquet",
    "public_core_val.parquet",
    "when2call_pref_val.parquet",
    "nli_144_confirmation.parquet",
    "routing_cal.parquet",
)
QT_ID_TO_NAME = {0: "choice", 1: "score", 2: "noul"}
_POS_NOUL = frozenset({"true", "yes", "1"})
_NEG_NOUL = frozenset({"false", "no", "0"})


def _canonical_item_fingerprint(state: Any, question: str) -> str:
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    payload = f"{st}\n||{question.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_blocked_fingerprints(manifest_paths: Sequence[Path]) -> set[str]:
    """Collect blocked prompt/state SHA-256 digests from confirmation/sealed manifests.

    Fails closed if any specified manifest path is missing, non-file, unreadable,
    malformed, or yields zero usable fingerprints.
    """
    blocked: set[str] = set()
    for mp in manifest_paths:
        p = Path(mp).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Blocked manifest does not exist: {p}")
        if not p.is_file():
            raise ValueError(f"Blocked manifest is not a regular file: {p}")
        raw_text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            obj = json.loads(raw_text)
            if isinstance(obj, list):
                rows = obj
            elif isinstance(obj, Mapping):
                rows = obj.get("items", obj.get("cases"))
                if not isinstance(rows, list):
                    raise ValueError(f"Blocked JSON manifest missing list/'items'/'cases': {p}")
            else:
                raise ValueError(f"Blocked JSON manifest must be a list or mapping: {p}")
        else:
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

        manifest_fps: set[str] = set()
        for r in rows:
            if isinstance(r, Mapping):
                q = str(r.get("question") or r.get("instructions") or "").strip()
                if q:
                    manifest_fps.add(_canonical_item_fingerprint(r.get("state"), q))
        if not manifest_fps:
            raise ValueError(f"Blocked manifest yielded 0 usable fingerprints: {p}")
        blocked.update(manifest_fps)
    return blocked


def assert_zero_manifest_overlap(
    items: Sequence[Mapping[str, Any]],
    blocked: set[str],
    *,
    split_name: str,
) -> int:
    """Abort if any item collides with blocked confirmation/sealed fingerprints."""
    if not blocked:
        return 0
    hits = 0
    for it in items:
        fp = _canonical_item_fingerprint(it.get("state"), str(it.get("question") or ""))
        if fp in blocked:
            hits += 1
    if hits > 0:
        raise RuntimeError(
            f"Firewall violation: {hits} overlapping item(s) in {split_name!r} matched blocked manifests!"
        )
    return 0


def extract_target_map(raw_g: Mapping[str, Any], kind: str, option_keys: Sequence[str]) -> dict[str, float] | None:
    """Extract canonical `{option_key: prob}` target map independent of slot order."""
    probs_map = raw_g.get("probabilities")
    if kind == "noul":
        p_true: float | None = None
        if isinstance(probs_map, Mapping):
            low = {str(k).strip().lower(): float(v) for k, v in probs_map.items()}
            for pk in _POS_NOUL:
                if pk in low:
                    p_true = low[pk]
                    break
            if p_true is None:
                for nk in _NEG_NOUL:
                    if nk in low:
                        p_true = 1.0 - low[nk]
                        break
        elif raw_g.get("noul") is not None:
            p_true = float(raw_g["noul"])
        elif raw_g.get("score") is not None:
            p_true = float(raw_g["score"])
        elif raw_g.get("verdict") is not None:
            p_true = 1.0 if bool(raw_g["verdict"]) else 0.0
        elif raw_g.get("label") is not None:
            lbl = str(raw_g["label"]).strip().lower()
            if lbl in _POS_NOUL:
                p_true = 1.0
            elif lbl in _NEG_NOUL:
                p_true = 0.0
        if p_true is None or not math.isfinite(p_true):
            return None
        p_true = min(1.0, max(0.0, float(p_true)))
        return {"true": p_true, "false": 1.0 - p_true}

    if isinstance(probs_map, Mapping):
        vec = [float(probs_map.get(str(k), 0.0)) for k in option_keys]
        tot = sum(vec)
        if tot > 1e-9 and all(math.isfinite(v) and v >= 0.0 for v in vec):
            return {str(k): v / tot for k, v in zip(option_keys, vec)}

    lbl = raw_g.get("choice")
    if lbl is None:
        lbl = raw_g.get("score")
    if lbl is None:
        lbl = raw_g.get("label")
    if lbl is not None:
        s_lbl = str(lbl)
        if s_lbl in option_keys:
            return {str(k): (1.0 if str(k) == s_lbl else 0.0) for k in option_keys}
    return None


def align_target_vector(target_map: Mapping[str, float], kind: str, opt_keys: Sequence[str]) -> list[float]:
    """Align a `{option_key: prob}` target map to `prepare_eg2_decision_batch` `opt_keys`."""
    if kind == "noul":
        p_true = float(target_map.get("true", target_map.get("yes", target_map.get("1", 0.5))))
        p_false = 1.0 - p_true
        vec: list[float] = []
        for k in opt_keys:
            kl = str(k).strip().lower()
            vec.append(p_true if kl in _POS_NOUL else (p_false if kl in _NEG_NOUL else 0.5))
        tot = sum(vec)
        return [v / tot for v in vec] if tot > 0 else [0.5 for _ in opt_keys]

    vec = [float(target_map.get(str(k), 0.0)) for k in opt_keys]
    tot = sum(vec)
    if tot > 0.0:
        return [v / tot for v in vec]
    return [1.0 / max(1, len(opt_keys)) for _ in opt_keys]


def parse_eg2_eval_cal_parquet(path: Path, *, max_rows: int = 0) -> list[dict[str, Any]]:
    """Parse a TestForge `eval_cal/*.parquet` file into EG2 calibration items."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rows = table.to_pylist()
    if max_rows > 0 and len(rows) > max_rows:
        rows = rows[:max_rows]

    items: list[dict[str, Any]] = []
    for row in rows:
        state = row.get("state")
        q_dict = _maybe_json(row.get("questions"))
        g_dict = _maybe_json(row.get("gold"))
        if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping):
            continue
        for qid, raw_q in q_dict.items():
            if not isinstance(raw_q, Mapping):
                continue
            kind = str(raw_q.get("type") or raw_q.get("kind") or "").strip().lower()
            if kind == "verify":
                kind = "noul"
            if kind not in KIND_TO_TYPE_ID:
                continue
            instr = raw_q.get("instructions") if raw_q.get("instructions") is not None else raw_q.get("prompt")
            if isinstance(instr, Mapping):
                q_text = json.dumps(instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            else:
                q_text = str(instr or qid).strip() or str(qid)
            criteria = raw_q.get("criteria")
            if isinstance(criteria, Mapping):
                options_arg: dict[str, str] = {str(k): str(v or "") for k, v in criteria.items()}
                if kind == "noul":
                    low_c = {k.strip().lower(): v for k, v in options_arg.items()}
                    if "true" not in options_arg and "yes" in low_c:
                        options_arg["true"] = low_c["yes"]
                    if "false" not in options_arg and "no" in low_c:
                        options_arg["false"] = low_c["no"]
            elif isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
                options_arg = {str(idx): str(v or "") for idx, v in enumerate(criteria)}
            else:
                continue
            raw_g = g_dict.get(qid)
            if not isinstance(raw_g, Mapping):
                continue
            tmap = extract_target_map(raw_g, kind, list(options_arg.keys()))
            if tmap is None:
                continue
            items.append(
                {
                    "state": state,
                    "question": q_text,
                    "kind": kind,
                    "options": options_arg,
                    "target_map": tmap,
                    "q_type_id": KIND_TO_TYPE_ID[kind],
                    "domain": "text",
                    "source": path.stem,
                }
            )
    return items


def _convert_mm_split_items(mm_items: Sequence[Mapping[str, Any]], *, domain: str) -> list[dict[str, Any]]:
    """Normalize `fit_mm_calibration` items into EG2 `prepare_eg2_decision_batch` shape."""
    out: list[dict[str, Any]] = []
    for it in mm_items:
        opts = dict(it["options"])
        keys = list(opts.keys())
        tgt = list(it["target"])
        kind = str(it["kind"]).lower()
        tmap = {str(k): float(p) for k, p in zip(keys, tgt)}
        if kind == "noul":
            # `fit_mm_calibration` puts true at index 0 unless options order differs; resolve via key first
            low = {str(k).lower(): float(v) for k, v in tmap.items()}
            p_true = float(low.get("true", low.get("yes", tgt[0])))
            tmap = {"true": p_true, "false": 1.0 - p_true}
        row: dict[str, Any] = {
            "state": it.get("state", ""),
            "question": str(it["question"]),
            "kind": kind,
            "options": opts,
            "target_map": tmap,
            "q_type_id": KIND_TO_TYPE_ID[kind],
            "domain": domain,
            "source": str(it.get("source", domain)),
        }
        if it.get("image") is not None:
            row["images"] = [it["image"]]
        elif it.get("images") is not None:
            row["images"] = it["images"]
        if it.get("audio") is not None:
            aud = it["audio"]
            if isinstance(aud, Mapping) and "array" in aud:
                row["audio"] = np.asarray(aud["array"], dtype=np.float32)
            else:
                row["audio"] = np.asarray(aud, dtype=np.float32)
        out.append(row)
    return out


def _compute_group_balanced_weights(items: Sequence[Mapping[str, Any]]) -> list[float]:
    """Assign balanced inverse-group weights so large splits don't drown smaller modalities/rubrics."""
    counts: collections.Counter[tuple[str, int]] = collections.Counter()
    keys: list[tuple[str, int]] = []
    for it in items:
        key = (str(it.get("domain", "text")), int(it["q_type_id"]))
        counts[key] += 1
        keys.append(key)
    n_groups = max(1, len(counts))
    return [1.0 / (float(n_groups) * float(counts[k])) for k in keys]


@torch.inference_mode()
def collect_raw_eg2_logits(
    model: HerbEmbeddingGemma2,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 8,
    max_seq_len: int = 8192,
) -> tuple[list[list[float]], list[list[float]], list[int], list[dict[str, Any]]]:
    """Extract raw uncalibrated FP64 logits + target vectors aligned to `opt_keys`."""
    model.eval()
    logits_all: list[list[float]] = []
    targets_all: list[list[float]] = []
    q_types_all: list[int] = []
    kept_items: list[dict[str, Any]] = []

    # Sort items by approximate text length so chunk padding is minimal (order-agnostic for calibration fitting)
    def _approx_len(it: Mapping[str, Any]) -> int:
        st = it.get("state")
        st_l = len(st) if isinstance(st, str) else len(json.dumps(st, ensure_ascii=False)) if st is not None else 0
        op = it.get("options") or {}
        op_l = sum(len(str(v)) for v in (op.values() if isinstance(op, Mapping) else op))
        has_mm = 100000 if (it.get("audio") is not None or it.get("images") is not None) else 0
        return has_mm + st_l + len(str(it.get("question") or "")) + op_l

    sorted_items = sorted(items, key=_approx_len)
    use_bf16 = device.type == "cuda"
    for start in range(0, len(sorted_items), max(1, int(batch_size))):
        chunk = sorted_items[start : start + max(1, int(batch_size))]
        # Audio/image heterogenous chunks safely fall back to batch_size=1 if mixed
        sub_chunks: list[Sequence[Mapping[str, Any]]]
        has_aud = any(it.get("audio") is not None for it in chunk)
        has_img = any(it.get("images") is not None for it in chunk)
        if len(chunk) > 1 and (has_aud or has_img):
            sub_chunks = [[it] for it in chunk]
        else:
            sub_chunks = [chunk]

        for sub in sub_chunks:
            batch = prepare_eg2_decision_batch(processor, sub, max_seq_len=max_seq_len)
            dev_in = move_model_inputs(batch["model_inputs"], device)
            amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with amp_ctx:
                out = model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=batch["q_types"].to(device=device),
                )
            raw_logits = out["logits"].detach().float().cpu()
            opt_mask = out["opt_mask"].detach().cpu()
            for bi, keys in enumerate(batch["opt_keys"]):
                it = dict(sub[bi])
                k = len(keys)
                valid_vec = raw_logits[bi, :k]
                mask_vec = opt_mask[bi, :k]
                if not bool(mask_vec.all()):
                    continue
                target_vec = align_target_vector(it["target_map"], it["kind"], keys)
                logits_all.append([float(x) for x in valid_vec.tolist()])
                targets_all.append(target_vec)
                q_types_all.append(int(it["q_type_id"]))
                kept_items.append(it)
    return logits_all, targets_all, q_types_all, kept_items


def evaluate_calibrator_on_records(
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int],
    calibrator: LogCardinalityTemperatureCalibrator,
) -> dict[str, Any]:
    """Compute overall and per-primitive calibration metrics (`soft_nll`, `brier`, `ece`, `accuracy`)."""
    if not logits_list:
        return {"overall": {"n_rows": 0.0}, "by_primitive": {}}
    probs = [calibrator.calibrate_probs(z, qt).tolist() for z, qt in zip(logits_list, q_types)]
    overall = evaluate_predictions(probs, list(targets_list), list(q_types))
    by_prim: dict[str, Any] = {}
    for t_id, t_name in QT_ID_TO_NAME.items():
        idxs = [i for i, qt in enumerate(q_types) if int(qt) == t_id]
        if idxs:
            by_prim[t_name] = evaluate_predictions(
                [probs[i] for i in idxs],
                [targets_list[i] for i in idxs],
                [q_types[i] for i in idxs],
            )
    return {"overall": overall, "by_primitive": by_prim}


def fit_and_gate_eg2_calibrator(
    *,
    fit_logits: Sequence[Sequence[float]],
    fit_targets: Sequence[Sequence[float]],
    fit_qtypes: Sequence[int],
    fit_weights: Sequence[float] | None,
    ood_splits: Mapping[str, tuple[Sequence[Sequence[float]], Sequence[Sequence[float]], Sequence[int]]],
    brier_weight: float = 0.25,
    l2_reg: float = 1e-4,
    nll_tol: float = 1e-4,
    brier_tol: float = 1e-4,
    non_sharpening_types: Sequence[int] = (1,),
) -> tuple[LogCardinalityTemperatureCalibrator, dict[str, Any]]:
    """Fit 6-param `(cal_a, cal_b)` with `score` non-sharpening (`cal_a[1] >= 0`) & OOD non-regression gate."""
    raw_cal = LogCardinalityTemperatureCalibrator([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    cand_cal = LogCardinalityTemperatureCalibrator([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    fit_summary = cand_cal.fit(
        fit_logits,
        fit_targets,
        fit_qtypes,
        sample_weights=fit_weights,
        brier_weight=brier_weight,
        l2_reg=l2_reg,
        non_sharpening_types=tuple(non_sharpening_types),
    )

    if 1 in non_sharpening_types and (float(cand_cal.a[1]) < -1e-9 or float(cand_cal.b[1]) < -1e-9):
        raise AssertionError(
            f"Score non-sharpening violation: cal_a[1]={cand_cal.a[1]}, cal_b[1]={cand_cal.b[1]}"
        )
    for t_chk in non_sharpening_types:
        if float(cand_cal.a[int(t_chk)]) < -1e-9:
            raise AssertionError(
                f"Non-sharpening violation on type {t_chk}: cal_a[{t_chk}]={cand_cal.a[int(t_chk)]}"
            )

    pooled_z: list[Sequence[float]] = []
    pooled_y: list[Sequence[float]] = []
    pooled_t: list[int] = []
    for zs, ys, ts in ood_splits.values():
        pooled_z.extend(zs)
        pooled_y.extend(ys)
        pooled_t.extend(ts)

    if not pooled_z:
        raise ValueError("Cannot validate EG2 calibration: zero held-out OOD validation samples provided.")

    raw_pooled = evaluate_calibrator_on_records(pooled_z, pooled_y, pooled_t, raw_cal)
    cand_pooled = evaluate_calibrator_on_records(pooled_z, pooled_y, pooled_t, cand_cal)

    # Check per-primitive pooled OOD NLL & Brier non-regression; zero out any primitive that regresses OOD
    guarded_cal = LogCardinalityTemperatureCalibrator(cand_cal.a.copy(), cand_cal.b.copy())
    primitive_checks: dict[str, Any] = {}
    reverted_types: list[str] = []
    for t_id, t_name in QT_ID_TO_NAME.items():
        r_m = raw_pooled["by_primitive"].get(t_name)
        c_m = cand_pooled["by_primitive"].get(t_name)
        if not r_m or not c_m:
            primitive_checks[t_name] = {"status": "NO_OOD_SAMPLES", "kept": False}
            guarded_cal.a[t_id] = 0.0
            guarded_cal.b[t_id] = 0.0
            reverted_types.append(t_name)
            continue
        dnll = float(c_m["soft_nll"] - r_m["soft_nll"])
        dbrier = float(c_m["brier"] - r_m["brier"])
        dece = float(c_m["ece"] - r_m["ece"])
        ok = (dnll <= nll_tol) and (dbrier <= brier_tol)
        if not ok:
            guarded_cal.a[t_id] = 0.0
            guarded_cal.b[t_id] = 0.0
            reverted_types.append(t_name)
        primitive_checks[t_name] = {
            "status": "PASS" if ok else "REVERTED_OOD_REGRESSION",
            "kept": ok,
            "raw_nll": round(float(r_m["soft_nll"]), 6),
            "cand_nll": round(float(c_m["soft_nll"]), 6),
            "delta_nll": round(dnll, 6),
            "raw_brier": round(float(r_m["brier"]), 6),
            "cand_brier": round(float(c_m["brier"]), 6),
            "delta_brier": round(dbrier, 6),
            "raw_ece": round(float(r_m["ece"]), 6),
            "cand_ece": round(float(c_m["ece"]), 6),
            "delta_ece": round(dece, 6),
        }

    final_pooled = evaluate_calibrator_on_records(pooled_z, pooled_y, pooled_t, guarded_cal)
    per_split_report: dict[str, Any] = {}
    split_regressions: list[str] = []
    for sname, (zs, ys, ts) in ood_splits.items():
        if not zs:
            continue
        rm = evaluate_calibrator_on_records(zs, ys, ts, raw_cal)["overall"]
        fm = evaluate_calibrator_on_records(zs, ys, ts, guarded_cal)["overall"]
        dnll = float(fm["soft_nll"] - rm["soft_nll"])
        dbrier = float(fm["brier"] - rm["brier"])
        regressed = (dnll > (0.005 if rm["n_rows"] >= 50 else 0.02)) or (dbrier > 0.002)
        if regressed:
            split_regressions.append(sname)
        per_split_report[sname] = {
            "n": int(rm["n_rows"]),
            "raw": {k: round(float(rm[k]), 6) for k in ("accuracy", "soft_nll", "brier", "ece", "conf_minus_acc")},
            "calibrated": {k: round(float(fm[k]), 6) for k in ("accuracy", "soft_nll", "brier", "ece", "conf_minus_acc")},
            "delta_nll": round(dnll, 6),
            "delta_brier": round(dbrier, 6),
            "delta_ece": round(float(fm["ece"] - rm["ece"]), 6),
        }

    overall_dnll = float(final_pooled["overall"]["soft_nll"] - raw_pooled["overall"]["soft_nll"])
    overall_dbrier = float(final_pooled["overall"]["brier"] - raw_pooled["overall"]["brier"])
    has_active = any(abs(float(x)) > 1e-9 for x in (*guarded_cal.a.tolist(), *guarded_cal.b.tolist()))
    gate_passed = (
        has_active
        and overall_dnll <= 0.0
        and overall_dbrier <= brier_tol
        and not split_regressions
    )
    if not gate_passed:
        final_cal = raw_cal
        verdict = "REJECTED_KEEP_RAW"
    elif reverted_types:
        final_cal = guarded_cal
        verdict = "PASSED_PARTIAL_GUARDED"
    else:
        final_cal = guarded_cal
        verdict = "PASSED_FULL"

    args_out_report = {
        "verdict": verdict,
        "gate_passed": gate_passed,
        "reverted_primitives": reverted_types,
        "split_regressions": split_regressions,
        "raw_candidate_params": cand_cal.to_dict(),
        "final_params": final_cal.to_dict(),
        "temperatures": {
            t_name: {f"K={k}": round(final_cal.temperature(t_id, k), 4) for k in (2, 4, 6, 20)}
            for t_id, t_name in QT_ID_TO_NAME.items()
        },
        "fit_summary": fit_summary,
        "primitive_checks": primitive_checks,
        "ood_pooled_raw": raw_pooled["overall"],
        "ood_pooled_final": evaluate_calibrator_on_records(pooled_z, pooled_y, pooled_t, final_cal)["overall"],
        "ood_splits": per_split_report,
    }
    return final_cal, args_out_report


def fit_modality_aware_eg2_calibrators(
    *,
    fit_by_modality: Mapping[str, tuple[Sequence[Sequence[float]], Sequence[Sequence[float]], Sequence[int], Sequence[float] | None]],
    ood_splits_by_modality: Mapping[str, Mapping[str, tuple[Sequence[Sequence[float]], Sequence[Sequence[float]], Sequence[int]]]],
    brier_weight: float = 0.25,
    l2_reg: float = 1e-4,
    non_sharpening_modalities: Sequence[str] = ("audio", "omni_av"),
    keep_unscaled_modalities: Sequence[str] = (),
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Fit and OOD-gate independent `(cal_a, cal_b)` per modality without cross-domain bleed.

    Each modality (`text`, `vision`, `audio`, `omni_av`) is fitted solely on its own disjoint
    fit pool and gated solely on its own disjoint OOD validation splits. Any modality that is
    explicitly unscaled or rejected by its own OOD gate emits `[0.0, 0.0, 0.0]` explicitly (never
    falling back to text `cal_a`/`cal_b`).
    """
    field_map = {
        "text": ("cal_a", "cal_b"),
        "vision": ("vision_cal_a", "vision_cal_b"),
        "audio": ("audio_cal_a", "audio_cal_b"),
        "omni_av": ("omni_cal_a", "omni_cal_b"),
    }
    keep_raw_set = {str(m).strip().lower() for m in keep_unscaled_modalities}
    non_sharp_set = {str(m).strip().lower() for m in non_sharpening_modalities}

    config_patch: dict[str, list[float]] = {}
    modality_reports: dict[str, Any] = {}
    for mod in ("text", "vision", "audio", "omni_av"):
        ak, bk = field_map[mod]
        fit_tuple = fit_by_modality.get(mod)
        ood_map = ood_splits_by_modality.get(mod) or {}
        if mod in keep_raw_set:
            config_patch[ak] = [0.0, 0.0, 0.0]
            config_patch[bk] = [0.0, 0.0, 0.0]
            raw_cal = LogCardinalityTemperatureCalibrator([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            pooled_z = [z for zs, _, _ in ood_map.values() for z in zs]
            pooled_y = [y for _, ys, _ in ood_map.values() for y in ys]
            pooled_t = [t for _, _, ts in ood_map.values() for t in ts]
            modality_reports[mod] = {
                "verdict": "EXPLICIT_UNSCALED",
                "gate_passed": True,
                "config_keys": [ak, bk],
                "params": {"cal_a": [0.0, 0.0, 0.0], "cal_b": [0.0, 0.0, 0.0]},
                "ood_pooled_raw": evaluate_calibrator_on_records(pooled_z, pooled_y, pooled_t, raw_cal)["overall"]
                if pooled_z
                else {"n_rows": 0.0},
            }
            continue
        if fit_tuple is None or not fit_tuple[0] or not ood_map:
            config_patch[ak] = [0.0, 0.0, 0.0]
            config_patch[bk] = [0.0, 0.0, 0.0]
            modality_reports[mod] = {
                "verdict": "NO_DATA_EXPLICIT_UNSCALED",
                "gate_passed": False,
                "config_keys": [ak, bk],
                "params": {"cal_a": [0.0, 0.0, 0.0], "cal_b": [0.0, 0.0, 0.0]},
            }
            continue
        fz, fy, ft, fw = fit_tuple
        ns_types: tuple[int, ...] = (0, 1, 2) if mod in non_sharp_set else (1,)
        cal, rep = fit_and_gate_eg2_calibrator(
            fit_logits=fz,
            fit_targets=fy,
            fit_qtypes=ft,
            fit_weights=fw,
            ood_splits=ood_map,
            brier_weight=brier_weight,
            l2_reg=l2_reg,
            non_sharpening_types=ns_types,
        )
        if rep["gate_passed"]:
            config_patch[ak] = [float(x) for x in cal.a.tolist()]
            config_patch[bk] = [float(x) for x in cal.b.tolist()]
        else:
            config_patch[ak] = [0.0, 0.0, 0.0]
            config_patch[bk] = [0.0, 0.0, 0.0]
        modality_reports[mod] = {**rep, "config_keys": [ak, bk]}

    text_ok = bool(modality_reports.get("text", {}).get("gate_passed"))
    return config_patch, {
        "schema_version": "eg2_modality_aware_calibration_v1",
        "gate_passed": text_ok,
        "config_patch": config_patch,
        "modalities": modality_reports,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--processor-path", type=str, default=None)
    p.add_argument("--eval-cal-dir", type=Path, default=Path("~/bucket/eval_cal").expanduser())
    p.add_argument("--fit-parquet", type=str, default=DEFAULT_FIT_PARQUET)
    p.add_argument("--extra-fit-parquet", type=Path, action="append", default=[])
    p.add_argument("--blocked-manifest", type=Path, action="append", default=[])
    p.add_argument("--allow-hf-mm", action="store_true", help="Also fit/OOD-test disjoint Vision, Audio & Omni AV splits.")
    p.add_argument(
        "--modality-aware",
        action="store_true",
        help="Fit & OOD-gate independent (cal_a/b, vision_cal_a/b, audio_cal_a/b, omni_cal_a/b) per modality.",
    )
    p.add_argument("--keep-audio-unscaled", action="store_true", help="With --modality-aware, set audio_cal_a/b=[0,0,0].")
    p.add_argument("--mm-pope-n", type=int, default=400)
    p.add_argument("--mm-aokvqa-n", type=int, default=400)
    p.add_argument("--mm-ai2d-n", type=int, default=300)
    p.add_argument("--mm-adb-n", type=int, default=600)
    p.add_argument("--mm-esc50-n", type=int, default=300)
    p.add_argument("--mm-av-pairs", type=int, default=200)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--brier-weight", type=float, default=0.25)
    p.add_argument("--l2-reg", type=float, default=1e-4)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--write-config", action="store_true", help="Update herb_eg2_config.json only if OOD gate passes.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    ckpt_dir = args.ckpt_dir.expanduser().resolve()
    eval_cal_dir = args.eval_cal_dir.expanduser()
    blocked = collect_blocked_fingerprints(args.blocked_manifest)

    fit_items: list[dict[str, Any]] = []
    fit_pq_path = eval_cal_dir / args.fit_parquet
    if not fit_pq_path.is_file():
        raise FileNotFoundError(f"Missing fit calibration parquet: {fit_pq_path}")
    fit_items.extend(parse_eg2_eval_cal_parquet(fit_pq_path))
    for ep in args.extra_fit_parquet:
        fit_items.extend(parse_eg2_eval_cal_parquet(ep.expanduser()))

    ood_items_by_split: dict[str, list[dict[str, Any]]] = {}
    for fname in DEFAULT_TEXT_OOD_VAL_PARQUETS:
        p = eval_cal_dir / fname
        if p.is_file():
            ood_items_by_split[p.stem] = parse_eg2_eval_cal_parquet(p)

    if args.allow_hf_mm:
        v_fit_raw, v_test_raw = build_vision_splits(
            pope_n=args.mm_pope_n, aokvqa_n=args.mm_aokvqa_n, ai2d_n=args.mm_ai2d_n
        )
        a_fit_raw, a_test_raw = build_audio_splits(adb_max_rows=args.mm_adb_n, esc50_n=args.mm_esc50_n)
        av_fit_raw, av_test_raw = build_omni_av_splits(
            v_fit_raw, v_test_raw, a_fit_raw, a_test_raw, pairs_per_split=args.mm_av_pairs
        )
        fit_items.extend(_convert_mm_split_items(v_fit_raw, domain="vision"))
        fit_items.extend(_convert_mm_split_items(a_fit_raw, domain="audio"))
        fit_items.extend(_convert_mm_split_items(av_fit_raw, domain="omni"))
        ood_items_by_split["vision_disjoint_ood"] = _convert_mm_split_items(v_test_raw, domain="vision")
        ood_items_by_split["audio_disjoint_ood"] = _convert_mm_split_items(a_test_raw, domain="audio")
        ood_items_by_split["omni_av_disjoint_ood"] = _convert_mm_split_items(av_test_raw, domain="omni")

    assert_zero_manifest_overlap(fit_items, blocked, split_name="calibration_fit")
    for sname, sitems in ood_items_by_split.items():
        assert_zero_manifest_overlap(sitems, blocked, split_name=f"ood_val:{sname}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fallback_proc = resolve_eg2_processor_source(str(ckpt_dir), processor_path=args.processor_path)
    model, processor = load_eg2_checkpoint(
        ckpt_dir,
        fallback_backbone_path=fallback_proc,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    if (args.processor_path or "").strip():
        processor = resolve_eg2_processor(
            str(ckpt_dir),
            processor_path=args.processor_path,
            backbone_model_id=model.config.backbone_name_or_path,
        )

    fit_z, fit_y, fit_t, fit_kept = collect_raw_eg2_logits(
        model, processor, fit_items, device=device, batch_size=args.batch_size, max_seq_len=args.max_seq_len
    )
    fit_w = _compute_group_balanced_weights(fit_kept)

    ood_records: dict[str, tuple[list[list[float]], list[list[float]], list[int]]] = {}
    for sname, sitems in ood_items_by_split.items():
        zs, ys, ts, _ = collect_raw_eg2_logits(
            model, processor, sitems, device=device, batch_size=args.batch_size, max_seq_len=args.max_seq_len
        )
        if zs:
            ood_records[sname] = (zs, ys, ts)

    if args.modality_aware:
        mod_map = {"text": "text", "vision": "vision", "audio": "audio", "omni": "omni_av", "omni_av": "omni_av"}
        fit_by_mod: dict[str, tuple[list[list[float]], list[list[float]], list[int], list[float]]] = {}
        for mod_key in ("text", "vision", "audio", "omni_av"):
            idxs = [i for i, it in enumerate(fit_kept) if mod_map.get(str(it.get("domain", "text")), "text") == mod_key]
            if idxs:
                m_items = [fit_kept[i] for i in idxs]
                fit_by_mod[mod_key] = (
                    [fit_z[i] for i in idxs],
                    [fit_y[i] for i in idxs],
                    [fit_t[i] for i in idxs],
                    _compute_group_balanced_weights(m_items),
                )
        ood_by_mod: dict[str, dict[str, tuple[Sequence[Sequence[float]], Sequence[Sequence[float]], Sequence[int]]]] = {
            "text": {},
            "vision": {},
            "audio": {},
            "omni_av": {},
        }
        for sname, rec in ood_records.items():
            if sname == "vision_disjoint_ood":
                ood_by_mod["vision"][sname] = rec
            elif sname == "audio_disjoint_ood":
                ood_by_mod["audio"][sname] = rec
            elif sname == "omni_av_disjoint_ood":
                ood_by_mod["omni_av"][sname] = rec
            else:
                ood_by_mod["text"][sname] = rec
        config_patch, report = fit_modality_aware_eg2_calibrators(
            fit_by_modality=fit_by_mod,
            ood_splits_by_modality=ood_by_mod,
            brier_weight=args.brier_weight,
            l2_reg=args.l2_reg,
            keep_unscaled_modalities=("audio",) if args.keep_audio_unscaled else (),
        )
        report["final_params"] = config_patch
    else:
        final_cal, report = fit_and_gate_eg2_calibrator(
            fit_logits=fit_z,
            fit_targets=fit_y,
            fit_qtypes=fit_t,
            fit_weights=fit_w,
            ood_splits=ood_records,
            brier_weight=args.brier_weight,
            l2_reg=args.l2_reg,
        )
        config_patch = final_cal.to_dict()

    report["ckpt_dir"] = str(ckpt_dir)
    report["blocked_manifests"] = [str(Path(mp).expanduser()) for mp in args.blocked_manifest]
    report["blocked_fingerprint_count"] = len(blocked)
    report["blocked_overlap_count"] = 0
    report["fit_n"] = len(fit_z)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["config_written"] = False

    if args.write_config and report["gate_passed"]:
        cfg_path = ckpt_dir / "herb_eg2_config.json"
        bak_path = ckpt_dir / "herb_eg2_config.json.raw_bak"
        if cfg_path.is_file() and not bak_path.exists():
            shutil.copy2(cfg_path, bak_path)
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data.update(config_patch)
        cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
        report["config_written"] = True

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report.get("verdict", "MODALITY_AWARE"), "final_params": report["final_params"], "config_written": report["config_written"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
