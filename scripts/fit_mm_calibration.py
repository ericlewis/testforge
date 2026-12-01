#!/usr/bin/env python3
"""Fit and out-of-sample validate 6-parameter log-cardinality thermometer calibration
for Herb multimodal checkpoints (Herb-240M-VL v2.1 and Herb-Omni v2.1).

Fits strictly in FP64 on raw uncalibrated logits (`calibrate=False`) from the BF16
checkpoint for every supported modality:
  - Text (`decision_config.cal_a`, `decision_config.cal_b`):
      fit on `eval_cal/v11_ood_cal.parquet`, validated out-of-sample on
      `v11_val_balanced`, `amber_gold_val`, `public_core_val`,
      `when2call_pref_val`, `nli_144_confirmation`, and `routing_cal`.
  - Vision (`vision_cal_a`, `vision_cal_b`):
      image-disjoint 50/50 fit/test across POPE (`noul`, K=2), A-OKVQA (`choice`,
      K=2/4/6/8 for cardinality slope), and AI2D (`choice`, K=4).
  - Audio (`audio_cal_a`, `audio_cal_b`, Omni only):
      audio-disjoint 50/50 fit/test across AudioDecisionBench-v0 (real typed audio
      decisions spanning K=2..70) and ESC-50 (`choice` K=4/8 + `noul` K=2).
  - Audio+Vision (`omni_cal_a`, `omni_cal_b`, Omni only):
      image-and-audio-disjoint 50/50 fit/test AV joint match (`choice` K=2/4/6)
      and AV joint verify (`noul` K=2).

Also evaluates BF16-fitted calibration transfer onto the corresponding FP8 staged
checkpoint to verify quantization calibration parity. Writes structured JSON
receipts and non-destructive `config_patch` blocks without mutating staged weights.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

QT_NAME_TO_ID = {"choice": 0, "score": 1, "noul": 2}
QT_ID_TO_NAME = {0: "choice", 1: "score", 2: "noul"}
_POS_NOUL = frozenset({"true", "yes", "1"})
_NEG_NOUL = frozenset({"false", "no", "0"})


def softmax_np(logits: Sequence[float] | np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    s = float(np.sum(e))
    if not math.isfinite(s) or s <= 0.0:
        return np.full_like(z, 1.0 / max(1, len(z)), dtype=np.float64)
    return e / s


@dataclass
class ThermometerCalibrator:
    """Exact mirror of `testforge.calibration.calibrator.LogCardinalityTemperatureCalibrator`."""

    a: np.ndarray
    b: np.ndarray

    def __init__(self, a: Sequence[float] | None = None, b: Sequence[float] | None = None):
        self.a = np.asarray(a if a is not None else [0.0, 0.0, 0.0], dtype=np.float64)
        self.b = np.asarray(b if b is not None else [0.0, 0.0, 0.0], dtype=np.float64)

    def temperature(self, q_type: int, k: int) -> float:
        log_t = float(self.a[q_type] + self.b[q_type] * math.log(max(2, int(k)) / 2.0))
        log_t = max(-2.5, min(2.5, log_t))
        return math.exp(log_t)

    def calibrate_probs(self, logits: Sequence[float] | np.ndarray, q_type: int) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        return softmax_np(arr / self.temperature(q_type, len(arr)))

    def fit(
        self,
        logits_list: Sequence[Sequence[float]],
        targets_list: Sequence[Sequence[float]],
        q_types: Sequence[int],
        *,
        brier_weight: float = 0.25,
        l2_reg: float = 1e-4,
        max_iter: int = 200,
        min_slope_samples: int = 50,
    ) -> dict[str, Any]:
        n = len(logits_list)
        if n == 0:
            raise ValueError("Cannot fit calibrator on empty dataset")

        summary: dict[str, Any] = {}
        for t_id in (0, 1, 2):
            idxs = [i for i, qt in enumerate(q_types) if int(qt) == t_id]
            if not idxs:
                continue
            n_t = len(idxs)
            t_widths = [len(logits_list[i]) for i in idxs]
            max_k = max(t_widths)
            Z = np.zeros((n_t, max_k), dtype=np.float64)
            Y = np.zeros((n_t, max_k), dtype=np.float64)
            valid_mask = np.zeros((n_t, max_k), dtype=bool)
            for r, idx in enumerate(idxs):
                w = t_widths[r]
                if w > 0:
                    Z[r, :w] = np.asarray(logits_list[idx], dtype=np.float64)
                    Y[r, :w] = np.asarray(targets_list[idx], dtype=np.float64)
                    valid_mask[r, :w] = True

            t_log_k = np.asarray([math.log(max(2, w) / 2.0) for w in t_widths], dtype=np.float64)
            t_w = np.full(n_t, 1.0 / float(n_t), dtype=np.float64)
            has_k_spread = bool(np.ptp(t_log_k) > 1e-6 and n_t >= min_slope_samples)

            def _objective(params: np.ndarray) -> float:
                a_t = float(params[0])
                b_t = float(params[1]) if has_k_spread else 0.0
                temps = np.exp(np.clip(a_t + b_t * t_log_k, -2.5, 2.5))[:, None]
                scaled = Z / temps
                row_max = np.max(np.where(valid_mask, scaled, -np.inf), axis=-1, keepdims=True)
                shifted = np.where(valid_mask, scaled - row_max, 0.0)
                exp_s = np.where(valid_mask, np.exp(shifted), 0.0)
                lse = np.log(np.clip(np.sum(exp_s, axis=-1, keepdims=True), 1e-300, None))
                log_p = np.where(valid_mask, shifted - lse, 0.0)
                p = np.where(valid_mask, np.exp(log_p), 0.0)
                nll = -np.sum(np.where(valid_mask, Y * log_p, 0.0), axis=-1)
                brier = np.sum(np.where(valid_mask, (p - Y) ** 2, 0.0), axis=-1)
                total = float(np.dot(t_w, nll + brier_weight * brier))
                reg = l2_reg * (a_t * a_t + b_t * b_t)
                return float(total + reg)

            res = minimize(
                _objective,
                x0=np.array([self.a[t_id], self.b[t_id] if has_k_spread else 0.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(-2.5, 2.5), (-1.5, 1.5)],
                options={"maxiter": max_iter},
            )
            self.a[t_id] = float(res.x[0])
            self.b[t_id] = float(res.x[1]) if has_k_spread else 0.0
            summary[QT_ID_TO_NAME[t_id]] = {
                "n": n_t,
                "k_min": int(min(t_widths)),
                "k_max": int(max(t_widths)),
                "has_k_spread": has_k_spread,
                "a": round(self.a[t_id], 6),
                "b": round(self.b[t_id], 6),
                "T_at_K2": round(self.temperature(t_id, 2), 4),
                "T_at_K4": round(self.temperature(t_id, 4), 4),
                "T_at_K6": round(self.temperature(t_id, 6), 4),
                "T_at_K20": round(self.temperature(t_id, 20), 4),
                "success": bool(res.success),
            }
        return summary


def compute_prob_metrics(
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int],
    calibrator: ThermometerCalibrator,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Computes accuracy, soft NLL, Brier, ECE (15-bin), and mean_conf - acc."""
    if not logits_list:
        return {"n": 0}

    def _subset_metrics(idxs: Sequence[int]) -> dict[str, Any]:
        if not idxs:
            return {"n": 0}
        confs = np.empty(len(idxs), dtype=np.float64)
        correct = np.empty(len(idxs), dtype=np.float64)
        nlls = np.empty(len(idxs), dtype=np.float64)
        briers = np.empty(len(idxs), dtype=np.float64)
        for pos, i in enumerate(idxs):
            p = calibrator.calibrate_probs(logits_list[i], int(q_types[i]))
            y = np.asarray(targets_list[i], dtype=np.float64)
            y_sum = float(np.sum(y))
            if y_sum > 0.0:
                y = y / y_sum
            pred_idx = int(np.argmax(p))
            gold_idx = int(np.argmax(y))
            confs[pos] = float(p[pred_idx])
            correct[pos] = 1.0 if pred_idx == gold_idx else 0.0
            nlls[pos] = float(-np.sum(y * np.log(np.clip(p, 1e-12, 1.0))))
            briers[pos] = float(np.sum((p - y) ** 2))

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = float(len(idxs))
        for b_i in range(n_bins):
            lo, hi = edges[b_i], edges[b_i + 1]
            mask = (confs >= lo) & (confs <= hi if b_i == n_bins - 1 else confs < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))

        acc = float(np.mean(correct))
        mean_conf = float(np.mean(confs))
        return {
            "n": len(idxs),
            "accuracy": round(acc, 5),
            "nll": round(float(np.mean(nlls)), 5),
            "brier": round(float(np.mean(briers)), 5),
            "ece": round(float(ece), 5),
            "mean_conf": round(mean_conf, 5),
            "conf_minus_acc": round(mean_conf - acc, 5),
        }

    out = {"overall": _subset_metrics(list(range(len(logits_list)))), "by_primitive": {}}
    for t_id, t_name in QT_ID_TO_NAME.items():
        sub = [i for i, qt in enumerate(q_types) if int(qt) == t_id]
        if sub:
            out["by_primitive"][t_name] = _subset_metrics(sub)
    return out


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s and s[0] in "{[":
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _extract_target_for_mm(
    raw_g: Mapping[str, Any],
    kind: str,
    keys: Sequence[str],
) -> list[float] | None:
    """Extracts target probability vector aligned to `modeling_herb_mm`'s exact option order.

    CRITICAL: For `noul`, `modeling_herb_mm._prepare_question_spec` ALWAYS orders options as
    `[("true", ...), ("false", ...)]`, so target probabilities MUST be `[p_true, p_false]`.
    """
    probs_map = raw_g.get("probabilities")
    if kind == "noul":
        p_true: float | None = None
        if isinstance(probs_map, Mapping):
            low = {str(k).strip().lower(): float(v) for k, v in probs_map.items()}
            for pk in ("true", "yes", "1"):
                if pk in low:
                    p_true = low[pk]
                    break
            if p_true is None:
                for nk in ("false", "no", "0"):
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
        return [p_true, 1.0 - p_true]

    # choice or score: preserve exact `keys` order
    if isinstance(probs_map, Mapping):
        vec = [float(probs_map.get(str(k), 0.0)) for k in keys]
        tot = sum(vec)
        if tot > 1e-9 and all(math.isfinite(v) and v >= 0.0 for v in vec):
            return [v / tot for v in vec]

    lbl = raw_g.get("choice")
    if lbl is None:
        lbl = raw_g.get("score")
    if lbl is None:
        lbl = raw_g.get("label")
    if lbl is not None:
        s_lbl = str(lbl)
        if s_lbl in keys:
            return [1.0 if str(k) == s_lbl else 0.0 for k in keys]
    return None


def parse_eval_cal_parquet(path: Path, *, max_rows: int = 0) -> list[dict[str, Any]]:
    """Parses a TestForge `eval_cal/*.parquet` file into standardized text decision items."""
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
            kind = str(raw_q.get("type") or raw_q.get("kind") or "").lower()
            if kind not in QT_NAME_TO_ID:
                continue
            instr = raw_q.get("instructions") if raw_q.get("instructions") is not None else raw_q.get("prompt")
            if isinstance(instr, Mapping):
                q_text = json.dumps(instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            else:
                q_text = str(instr or qid).strip() or str(qid)
            criteria = raw_q.get("criteria")
            if isinstance(criteria, Mapping):
                options_arg: Any = {str(k): str(v or "") for k, v in criteria.items()}
                if kind == "noul":
                    low_c = {k.strip().lower(): v for k, v in options_arg.items()}
                    if "true" not in options_arg and "yes" in low_c:
                        options_arg["true"] = low_c["yes"]
                    if "false" not in options_arg and "no" in low_c:
                        options_arg["false"] = low_c["no"]
                keys = list(options_arg.keys())
            elif isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
                options_arg = {str(idx): str(v or "") for idx, v in enumerate(criteria)}
                keys = list(options_arg.keys())
            else:
                continue
            raw_g = g_dict.get(qid)
            if not isinstance(raw_g, Mapping):
                continue
            target = _extract_target_for_mm(raw_g, kind, keys)
            if target is None:
                continue
            items.append(
                {
                    "state": state,
                    "question": q_text,
                    "kind": kind,
                    "options": options_arg,
                    "target": target,
                    "q_type_id": QT_NAME_TO_ID[kind],
                    "source": path.stem,
                }
            )
    return items


def _stable_group_is_fit(group_key: str) -> bool:
    h = hashlib.sha256(group_key.encode("utf-8")).digest()[0]
    return (h % 2) == 0


def build_vision_splits(
    *,
    pope_n: int = 800,
    aokvqa_n: int = 800,
    ai2d_n: int = 600,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly image-disjoint (vision_fit, vision_test) splits from public HF datasets."""
    from datasets import load_dataset

    rng = random.Random(seed)
    fit_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

    # 1. POPE (noul, K=2), grouped by image_source so fit/test share zero images
    ds_pope = load_dataset("lmms-lab/POPE", split="test")
    pope_idxs = list(range(len(ds_pope)))
    rng.shuffle(pope_idxs)
    pope_fit_cnt = pope_test_cnt = 0
    for idx in pope_idxs:
        if pope_fit_cnt >= pope_n // 2 and pope_test_cnt >= pope_n // 2:
            break
        row = ds_pope[idx]
        gkey = f"pope:{row.get('image_source', idx)}"
        is_fit = _stable_group_is_fit(gkey)
        if is_fit and pope_fit_cnt >= pope_n // 2:
            continue
        if not is_fit and pope_test_cnt >= pope_n // 2:
            continue
        ans = str(row["answer"]).strip().lower()
        if ans not in ("yes", "no"):
            continue
        item = {
            "state": "",
            "question": str(row["question"]).strip(),
            "kind": "noul",
            "options": {"true": "Yes, this is true of the image.", "false": "No, this is false of the image."},
            "target": [1.0, 0.0] if ans == "yes" else [0.0, 1.0],
            "q_type_id": QT_NAME_TO_ID["noul"],
            "image": row["image"].convert("RGB"),
            "source": "pope",
        }
        if is_fit:
            fit_items.append(item)
            pope_fit_cnt += 1
        else:
            test_items.append(item)
            pope_test_cnt += 1

    # 2. A-OKVQA (choice across K=2, K=4, K=6, K=8 for real cardinality spread), image-disjoint
    ds_aok = load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
    answer_pool: list[str] = []
    for row in ds_aok:
        for ch in row["choices"]:
            s = str(ch).strip()
            if s:
                answer_pool.append(s)
    answer_pool = sorted(set(answer_pool))

    aok_idxs = list(range(len(ds_aok)))
    rng.shuffle(aok_idxs)
    k_cycle = [2, 4, 4, 6, 8]
    aok_fit_cnt = aok_test_cnt = 0
    for seq_i, idx in enumerate(aok_idxs):
        if aok_fit_cnt >= aokvqa_n // 2 and aok_test_cnt >= aokvqa_n // 2:
            break
        row = ds_aok[idx]
        gkey = f"aokvqa:{row.get('question_id', idx)}"
        is_fit = _stable_group_is_fit(gkey)
        if is_fit and aok_fit_cnt >= aokvqa_n // 2:
            continue
        if not is_fit and aok_test_cnt >= aokvqa_n // 2:
            continue
        choices = [str(c).strip() for c in row["choices"]]
        gold_idx = int(row["correct_choice_idx"])
        if not (0 <= gold_idx < len(choices)):
            continue
        gold_txt = choices[gold_idx]
        other_txts = [c for j, c in enumerate(choices) if j != gold_idx]
        target_k = k_cycle[seq_i % len(k_cycle)]
        if target_k == 2:
            opts_list = [gold_txt, other_txts[0]]
        elif target_k == 4:
            opts_list = list(choices)
        else:
            extras: list[str] = []
            seen = {c.lower() for c in choices}
            while len(extras) < target_k - len(choices):
                cand = answer_pool[rng.randrange(len(answer_pool))]
                if cand.lower() not in seen:
                    seen.add(cand.lower())
                    extras.append(cand)
            opts_list = list(choices) + extras
        rng.shuffle(opts_list)
        gold_pos = opts_list.index(gold_txt)
        opt_map = {str(j): txt for j, txt in enumerate(opts_list)}
        target = [1.0 if j == gold_pos else 0.0 for j in range(len(opts_list))]
        item = {
            "state": "",
            "question": str(row["question"]).strip(),
            "kind": "choice",
            "options": opt_map,
            "target": target,
            "q_type_id": QT_NAME_TO_ID["choice"],
            "image": row["image"].convert("RGB"),
            "source": f"aokvqa_k{len(opts_list)}",
        }
        if is_fit:
            fit_items.append(item)
            aok_fit_cnt += 1
        else:
            test_items.append(item)
            aok_test_cnt += 1

    # 3. AI2D (choice, K=4), grouped by image content md5 for strict disjointness
    ds_ai2d = load_dataset("lmms-lab/ai2d", split="test")
    ai2d_idxs = list(range(len(ds_ai2d)))
    rng.shuffle(ai2d_idxs)
    ai2d_fit_cnt = ai2d_test_cnt = 0
    for idx in ai2d_idxs:
        if ai2d_fit_cnt >= ai2d_n // 2 and ai2d_test_cnt >= ai2d_n // 2:
            break
        row = ds_ai2d[idx]
        opts = [str(o).strip() for o in row["options"]]
        try:
            gold_idx = int(str(row["answer"]).strip())
        except ValueError:
            continue
        if not (0 <= gold_idx < len(opts)):
            continue
        im = row["image"].convert("RGB")
        im_key = f"ai2d:{hashlib.md5(im.resize((32, 32)).tobytes()).hexdigest()}"
        is_fit = _stable_group_is_fit(im_key)
        if is_fit and ai2d_fit_cnt >= ai2d_n // 2:
            continue
        if not is_fit and ai2d_test_cnt >= ai2d_n // 2:
            continue
        item = {
            "state": "",
            "question": str(row["question"]).strip(),
            "kind": "choice",
            "options": {str(j): o for j, o in enumerate(opts)},
            "target": [1.0 if j == gold_idx else 0.0 for j in range(len(opts))],
            "q_type_id": QT_NAME_TO_ID["choice"],
            "image": im,
            "source": "ai2d",
        }
        if is_fit:
            fit_items.append(item)
            ai2d_fit_cnt += 1
        else:
            test_items.append(item)
            ai2d_test_cnt += 1

    return fit_items, test_items


def _decode_audio_dict(audio_field: Mapping[str, Any]) -> dict[str, Any]:
    import soundfile as sf

    raw_bytes = audio_field.get("bytes")
    if raw_bytes:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    else:
        wav, sr = sf.read(audio_field["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return {"array": np.asarray(wav, dtype=np.float32), "sampling_rate": int(sr)}


def build_audio_splits(
    *,
    adb_max_rows: int = 1200,
    esc50_n: int = 600,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly audio-disjoint (audio_fit, audio_test) splits from ADB-v0 + ESC-50."""
    from datasets import Audio, load_dataset

    rng = random.Random(seed)
    fit_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

    # 1. AudioDecisionBench-v0 (choice across K=2..70), strictly split by group_id
    ds_adb = load_dataset("decagon-ai/AudioDecisionBench-v0", split="test").cast_column(
        "audio", Audio(decode=False)
    )
    adb_idxs = list(range(len(ds_adb)))
    rng.shuffle(adb_idxs)
    adb_fit_cnt = adb_test_cnt = 0
    for idx in adb_idxs:
        if adb_fit_cnt >= adb_max_rows // 2 and adb_test_cnt >= adb_max_rows // 2:
            break
        row = ds_adb[idx]
        gkey = f"adb:{row['group_id']}"
        is_fit = _stable_group_is_fit(gkey)
        if is_fit and adb_fit_cnt >= adb_max_rows // 2:
            continue
        if not is_fit and adb_test_cnt >= adb_max_rows // 2:
            continue
        rec = json.loads(row["record_json"])
        inp = rec.get("input") or {}
        sup = rec.get("supervision") or {}
        opts = inp.get("options") or []
        probs_map = sup.get("probabilities") or {}
        if len(opts) < 2 or len(opts) > 24 or not isinstance(probs_map, Mapping):
            continue
        keys = [str(o["id"]) for o in opts]
        opt_map = {str(o["id"]): str(o.get("text", o["id"])) for o in opts}
        vec = [float(probs_map.get(k, 0.0)) for k in keys]
        tot = sum(vec)
        if tot <= 1e-9 or not all(math.isfinite(v) and v >= 0.0 for v in vec):
            continue
        target = [v / tot for v in vec]
        audio_obj = _decode_audio_dict(row["audio"])
        # Cap long ADB clips to 20s to keep Spark runtime fast & memory bounded
        max_samples = 20 * audio_obj["sampling_rate"]
        if len(audio_obj["array"]) > max_samples:
            audio_obj["array"] = audio_obj["array"][:max_samples]
        item = {
            "state": str(inp.get("context") or ""),
            "question": str(inp.get("instruction") or row.get("instruction") or "").strip(),
            "kind": "choice",
            "options": opt_map,
            "target": target,
            "q_type_id": QT_NAME_TO_ID["choice"],
            "audio": audio_obj,
            "source": "audiodecisionbench_v0",
        }
        if is_fit:
            fit_items.append(item)
            adb_fit_cnt += 1
        else:
            test_items.append(item)
            adb_test_cnt += 1

    # 2. ESC-50: fold 4 -> fit, fold 5 -> test (choice K=4/8 + noul K=2)
    ds_esc = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
    cats = sorted(set(str(r["category"]) for r in ds_esc))
    esc_fit_rows = [r for r in ds_esc if int(r["fold"]) == 4]
    esc_test_rows = [r for r in ds_esc if int(r["fold"]) == 5]
    rng.shuffle(esc_fit_rows)
    rng.shuffle(esc_test_rows)

    def _add_esc(rows_src: list[dict[str, Any]], dest: list[dict[str, Any]], limit: int) -> None:
        for i, row in enumerate(rows_src[:limit]):
            cat = str(row["category"]).replace("_", " ")
            raw_cat = str(row["category"])
            audio_obj = _decode_audio_dict(row["audio"])
            # Choice item (alternating K=4 and K=8)
            k_choice = 4 if (i % 2 == 0) else 8
            distractors = [c.replace("_", " ") for c in rng.sample([c for c in cats if c != raw_cat], k_choice - 1)]
            opts = [cat] + distractors
            rng.shuffle(opts)
            gpos = opts.index(cat)
            dest.append(
                {
                    "state": "",
                    "question": "Which environmental sound is heard in this audio clip?",
                    "kind": "choice",
                    "options": {str(j): o for j, o in enumerate(opts)},
                    "target": [1.0 if j == gpos else 0.0 for j in range(len(opts))],
                    "q_type_id": QT_NAME_TO_ID["choice"],
                    "audio": audio_obj,
                    "source": f"esc50_k{k_choice}",
                }
            )
            # Noul verification item (50% positive, 50% negative)
            is_pos = (i % 2 == 0)
            query_cat = cat if is_pos else rng.choice([c for c in cats if c != raw_cat]).replace("_", " ")
            dest.append(
                {
                    "state": "",
                    "question": f"Does this audio recording contain the sound of {query_cat}?",
                    "kind": "noul",
                    "options": {"true": "Yes, that sound is present.", "false": "No, that sound is absent."},
                    "target": [1.0, 0.0] if is_pos else [0.0, 1.0],
                    "q_type_id": QT_NAME_TO_ID["noul"],
                    "audio": audio_obj,
                    "source": "esc50_noul",
                }
            )

    _add_esc(esc_fit_rows, fit_items, esc50_n // 2)
    _add_esc(esc_test_rows, test_items, esc50_n // 2)
    return fit_items, test_items


def build_omni_av_splits(
    vision_fit: Sequence[dict[str, Any]],
    vision_test: Sequence[dict[str, Any]],
    audio_fit: Sequence[dict[str, Any]],
    audio_test: Sequence[dict[str, Any]],
    *,
    pairs_per_split: int = 300,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly image-and-audio-disjoint AV joint match (choice K=2/4/6) & verify (noul K=2)."""
    rng = random.Random(seed)

    def _make_split(v_pool: Sequence[dict[str, Any]], a_pool: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        v_ch = [it for it in v_pool if it["kind"] == "choice" and it["source"].startswith("aokvqa")]
        a_esc = [it for it in a_pool if it["source"].startswith("esc50_k")]
        if not v_ch or not a_esc:
            return []
        out: list[dict[str, Any]] = []
        k_cycle = [2, 4, 6]
        for i in range(pairs_per_split):
            v_it = v_ch[i % len(v_ch)]
            a_it = a_esc[i % len(a_esc)]
            v_keys = list(v_it["options"].keys())
            v_gold = v_it["options"][v_keys[int(np.argmax(v_it["target"]))]]
            v_wrongs = [v_it["options"][k] for idx_k, k in enumerate(v_keys) if idx_k != int(np.argmax(v_it["target"]))]

            a_keys = list(a_it["options"].keys())
            a_gold = a_it["options"][a_keys[int(np.argmax(a_it["target"]))]]
            a_wrongs = [a_it["options"][k] for idx_k, k in enumerate(a_keys) if idx_k != int(np.argmax(a_it["target"]))]

            # 1. Joint AV choice (requires BOTH image answer AND audio sound)
            k_target = k_cycle[i % len(k_cycle)]
            joint_gold = f"Image: {v_gold} | Audio: {a_gold}"
            distractors = [
                f"Image: {v_gold} | Audio: {a_wrongs[0]}",
                f"Image: {v_wrongs[0]} | Audio: {a_gold}",
                f"Image: {v_wrongs[0]} | Audio: {a_wrongs[0]}",
                f"Image: {v_gold} | Audio: {a_wrongs[min(1, len(a_wrongs) - 1)]}",
                f"Image: {v_wrongs[min(1, len(v_wrongs) - 1)]} | Audio: {a_gold}",
            ]
            opts = [joint_gold] + distractors[: k_target - 1]
            rng.shuffle(opts)
            gpos = opts.index(joint_gold)
            out.append(
                {
                    "state": f"Visual question: {v_it['question']}",
                    "question": "Which option correctly describes BOTH the answer to the visual question and the sound in the audio clip?",
                    "kind": "choice",
                    "options": {str(j): o for j, o in enumerate(opts)},
                    "target": [1.0 if j == gpos else 0.0 for j in range(len(opts))],
                    "q_type_id": QT_NAME_TO_ID["choice"],
                    "image": v_it["image"],
                    "audio": a_it["audio"],
                    "source": f"av_joint_k{k_target}",
                }
            )
            # 2. Joint AV noul verify (50% both true, 25% wrong img, 25% wrong aud)
            mode = i % 4
            if mode in (0, 1):
                qv, qa, is_pos = v_gold, a_gold, True
            elif mode == 2:
                qv, qa, is_pos = v_wrongs[0], a_gold, False
            else:
                qv, qa, is_pos = v_gold, a_wrongs[0], False
            out.append(
                {
                    "state": f"Visual question: {v_it['question']}",
                    "question": f"Is it true that BOTH the visual answer is '{qv}' AND the audio clip contains '{qa}'?",
                    "kind": "noul",
                    "options": {"true": "Yes, both image and audio match.", "false": "No, at least one does not match."},
                    "target": [1.0, 0.0] if is_pos else [0.0, 1.0],
                    "q_type_id": QT_NAME_TO_ID["noul"],
                    "image": v_it["image"],
                    "audio": a_it["audio"],
                    "source": "av_joint_noul",
                }
            )
        return out

    return _make_split(vision_fit, audio_fit), _make_split(vision_test, audio_test)


def align_pass_logits(
    raw_logits: Sequence[float],
    inferred: str,
    meta: Mapping[str, Any],
) -> list[float]:
    """Reorders raw pass-0 logits from `modeling_herb_mm` into the caller's option order.

    For `choice`, `_prepare_question_spec` sorts/permutes options and records the exact
    pass-0 key order in `meta["perm_keys"][0]` vs caller order in `meta["orig_keys"]`.
    """
    vals = [float(x) for x in raw_logits]
    if inferred == "choice":
        orig_keys = list(meta["orig_keys"])
        perm_keys = list(meta["perm_keys"][0])
        pos = {k: j for j, k in enumerate(perm_keys)}
        return [vals[pos[k]] for k in orig_keys]
    return vals


def score_raw_logits(
    model: Any,
    items: Sequence[dict[str, Any]],
    *,
    batch_size: int = 24,
    max_seq_len: int = 4096,
) -> tuple[list[list[float]], list[list[float]], list[int]]:
    """Scores items with `calibrate=False` via `HerbMultimodalForDecisions` to get exact raw FP32 logits."""
    import torch

    logits_list: list[list[float]] = []
    targets_list: list[list[float]] = []
    q_types: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            passes = []
            chunk_meta: list[tuple[str, Mapping[str, Any]]] = []
            chunk_targets: list[list[float]] = []
            chunk_qts: list[int] = []
            for it in chunk:
                raw_state_ids = model._tokenize_state(it["state"])
                img = it.get("image")
                aud = it.get("audio")
                if hasattr(model, "_build_media_context_ext"):
                    prefix, vis_grids, aud_seq, use_vis, use_aud = model._build_media_context_ext(
                        images=img,
                        audio=aud,
                        sampling_rate=16000,
                    )
                    inferred, meta, q_passes = model._prepare_question_spec(
                        raw_state_ids,
                        question=it["question"],
                        options=it["options"] if it["kind"] != "score" else None,
                        levels=it["options"] if it["kind"] == "score" else None,
                        kind=it["kind"],
                        orders=1,
                        media_prefix=prefix,
                        vis_grids=vis_grids,
                        aud_seq=aud_seq,
                        use_vision=use_vis,
                        use_audio=use_aud,
                        max_seq_len=max_seq_len,
                        on_overflow="truncate",
                        warn_on_truncate=False,
                    )
                else:
                    prefix, vis_grids, use_vis, use_aud = model._build_media_context(
                        images=img,
                        audio=aud,
                        sampling_rate=16000,
                    )
                    inferred, meta, q_passes = model._prepare_question_spec(
                        raw_state_ids,
                        question=it["question"],
                        options=it["options"] if it["kind"] != "score" else None,
                        levels=it["options"] if it["kind"] == "score" else None,
                        kind=it["kind"],
                        orders=1,
                        media_prefix=prefix,
                        vis_grids=vis_grids,
                        use_vision=use_vis,
                        use_audio=use_aud,
                        max_seq_len=max_seq_len,
                        on_overflow="truncate",
                        warn_on_truncate=False,
                    )
                passes.append(q_passes[0])
                chunk_meta.append((inferred, meta))
                chunk_targets.append(it["target"])
                chunk_qts.append(int(it["q_type_id"]))

            out_logits = model._run_chunked_passes(
                passes,
                batch_size=batch_size,
                max_batch_tokens=32768,
                calibrate=False,
            )
            for lg, (inferred, meta), tgt, qt in zip(out_logits, chunk_meta, chunk_targets, chunk_qts):
                aligned = align_pass_logits(lg.detach().float().cpu().tolist(), inferred, meta)
                logits_list.append(aligned)
                targets_list.append(tgt)
                q_types.append(qt)
    return logits_list, targets_list, q_types


def evaluate_model_calibration(
    *,
    name: str,
    bf16_dir: Path,
    fp8_dir: Path | None,
    has_audio: bool,
    eval_cal_dir: Path,
    vision_fit: Sequence[dict[str, Any]],
    vision_test: Sequence[dict[str, Any]],
    audio_fit: Sequence[dict[str, Any]],
    audio_test: Sequence[dict[str, Any]],
    omni_fit: Sequence[dict[str, Any]],
    omni_test: Sequence[dict[str, Any]],
    text_fit: Sequence[dict[str, Any]],
    text_eval_splits: Mapping[str, Sequence[dict[str, Any]]],
    batch_size: int = 24,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForMultipleChoice

    t0 = time.time()
    print(f"\n[{name}] Loading BF16 model from {bf16_dir}...", flush=True)
    model = AutoModelForMultipleChoice.from_pretrained(str(bf16_dir), trust_remote_code=True).to("cuda").eval()

    cfg_path = bf16_dir / "config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    dc = cfg_json.get("decision_config", {})
    prev_text_cal = ThermometerCalibrator(dc.get("cal_a"), dc.get("cal_b"))
    zero_cal = ThermometerCalibrator()

    report: dict[str, Any] = {
        "model_name": name,
        "bf16_dir": str(bf16_dir),
        "fp8_dir": str(fp8_dir) if fp8_dir else None,
        "existing_config_calibration": {
            "cal_a": dc.get("cal_a", [0.0, 0.0, 0.0]),
            "cal_b": dc.get("cal_b", [0.0, 0.0, 0.0]),
            "vision_cal_a": cfg_json.get("vision_cal_a", [0.0, 0.0, 0.0]),
            "vision_cal_b": cfg_json.get("vision_cal_b", [0.0, 0.0, 0.0]),
            "audio_cal_a": cfg_json.get("audio_cal_a", [0.0, 0.0, 0.0]),
            "audio_cal_b": cfg_json.get("audio_cal_b", [0.0, 0.0, 0.0]),
            "omni_cal_a": cfg_json.get("omni_cal_a", [0.0, 0.0, 0.0]),
            "omni_cal_b": cfg_json.get("omni_cal_b", [0.0, 0.0, 0.0]),
        },
        "modalities": {},
        "config_patch": {},
    }

    # --- 1. TEXT ---
    print(f"[{name}] Scoring text fit ({len(text_fit)} items)...", flush=True)
    t_fit_l, t_fit_y, t_fit_q = score_raw_logits(model, text_fit, batch_size=batch_size)
    text_cal = ThermometerCalibrator()
    text_fit_summary = text_cal.fit(t_fit_l, t_fit_y, t_fit_q)
    text_splits_res: dict[str, Any] = {}
    for split_name, split_items in text_eval_splits.items():
        print(f"[{name}] Scoring text eval split '{split_name}' ({len(split_items)} items)...", flush=True)
        sl, sy, sq = score_raw_logits(model, split_items, batch_size=batch_size)
        text_splits_res[split_name] = {
            "uncalibrated": compute_prob_metrics(sl, sy, sq, zero_cal),
            "existing_config": compute_prob_metrics(sl, sy, sq, prev_text_cal),
            "fitted": compute_prob_metrics(sl, sy, sq, text_cal),
        }
    report["modalities"]["text"] = {
        "fit_split": "v11_ood_cal.parquet",
        "fit_summary": text_fit_summary,
        "cal_a": [round(float(x), 6) for x in text_cal.a.tolist()],
        "cal_b": [round(float(x), 6) for x in text_cal.b.tolist()],
        "held_out_evals": text_splits_res,
    }
    report["config_patch"]["decision_config.cal_a"] = report["modalities"]["text"]["cal_a"]
    report["config_patch"]["decision_config.cal_b"] = report["modalities"]["text"]["cal_b"]

    # --- 2. VISION ---
    print(f"[{name}] Scoring vision fit ({len(vision_fit)}) & test ({len(vision_test)})...", flush=True)
    vf_l, vf_y, vf_q = score_raw_logits(model, vision_fit, batch_size=batch_size)
    vt_l, vt_y, vt_q = score_raw_logits(model, vision_test, batch_size=batch_size)
    vis_cal = ThermometerCalibrator()
    vis_fit_summary = vis_cal.fit(vf_l, vf_y, vf_q)
    report["modalities"]["vision"] = {
        "fit_summary": vis_fit_summary,
        "vision_cal_a": [round(float(x), 6) for x in vis_cal.a.tolist()],
        "vision_cal_b": [round(float(x), 6) for x in vis_cal.b.tolist()],
        "held_out_test": {
            "uncalibrated": compute_prob_metrics(vt_l, vt_y, vt_q, zero_cal),
            "existing_fallback_text_cal": compute_prob_metrics(vt_l, vt_y, vt_q, prev_text_cal),
            "fitted_vision_cal": compute_prob_metrics(vt_l, vt_y, vt_q, vis_cal),
        },
    }
    report["config_patch"]["vision_cal_a"] = report["modalities"]["vision"]["vision_cal_a"]
    report["config_patch"]["vision_cal_b"] = report["modalities"]["vision"]["vision_cal_b"]

    # --- 3. AUDIO & OMNI AV (if Omni) ---
    aud_cal: ThermometerCalibrator | None = None
    omni_cal: ThermometerCalibrator | None = None
    if has_audio:
        print(f"[{name}] Scoring audio fit ({len(audio_fit)}) & test ({len(audio_test)})...", flush=True)
        af_l, af_y, af_q = score_raw_logits(model, audio_fit, batch_size=max(8, batch_size // 2))
        at_l, at_y, at_q = score_raw_logits(model, audio_test, batch_size=max(8, batch_size // 2))
        aud_cal = ThermometerCalibrator()
        aud_fit_summary = aud_cal.fit(af_l, af_y, af_q)
        report["modalities"]["audio"] = {
            "fit_summary": aud_fit_summary,
            "audio_cal_a": [round(float(x), 6) for x in aud_cal.a.tolist()],
            "audio_cal_b": [round(float(x), 6) for x in aud_cal.b.tolist()],
            "held_out_test": {
                "uncalibrated": compute_prob_metrics(at_l, at_y, at_q, zero_cal),
                "existing_fallback_text_cal": compute_prob_metrics(at_l, at_y, at_q, prev_text_cal),
                "fitted_audio_cal": compute_prob_metrics(at_l, at_y, at_q, aud_cal),
            },
        }
        report["config_patch"]["audio_cal_a"] = report["modalities"]["audio"]["audio_cal_a"]
        report["config_patch"]["audio_cal_b"] = report["modalities"]["audio"]["audio_cal_b"]

        print(f"[{name}] Scoring omni AV fit ({len(omni_fit)}) & test ({len(omni_test)})...", flush=True)
        of_l, of_y, of_q = score_raw_logits(model, omni_fit, batch_size=max(8, batch_size // 2))
        ot_l, ot_y, ot_q = score_raw_logits(model, omni_test, batch_size=max(8, batch_size // 2))
        omni_cal = ThermometerCalibrator()
        omni_fit_summary = omni_cal.fit(of_l, of_y, of_q)
        report["modalities"]["omni_av"] = {
            "fit_summary": omni_fit_summary,
            "omni_cal_a": [round(float(x), 6) for x in omni_cal.a.tolist()],
            "omni_cal_b": [round(float(x), 6) for x in omni_cal.b.tolist()],
            "held_out_test": {
                "uncalibrated": compute_prob_metrics(ot_l, ot_y, ot_q, zero_cal),
                "existing_fallback_text_cal": compute_prob_metrics(ot_l, ot_y, ot_q, prev_text_cal),
                "fitted_omni_cal": compute_prob_metrics(ot_l, ot_y, ot_q, omni_cal),
            },
        }
        report["config_patch"]["omni_cal_a"] = report["modalities"]["omni_av"]["omni_cal_a"]
        report["config_patch"]["omni_cal_b"] = report["modalities"]["omni_av"]["omni_cal_b"]

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- 4. FP8 TRANSFER PARITY CHECK ---
    if fp8_dir and fp8_dir.is_dir():
        print(f"[{name}] Loading FP8 model from {fp8_dir} for calibration transfer check...", flush=True)
        fp8_model = AutoModelForMultipleChoice.from_pretrained(str(fp8_dir), trust_remote_code=True).to("cuda").eval()
        fp8_res: dict[str, Any] = {}

        # Text transfer on v11_val_balanced + routing_cal
        for sp_name in ("v11_val_balanced", "routing_cal"):
            if sp_name in text_eval_splits:
                sl, sy, sq = score_raw_logits(fp8_model, text_eval_splits[sp_name], batch_size=batch_size)
                fp8_res[f"text_{sp_name}"] = {
                    "existing_config": compute_prob_metrics(sl, sy, sq, prev_text_cal),
                    "bf16_fitted_transfer": compute_prob_metrics(sl, sy, sq, text_cal),
                }

        # Vision transfer
        vt8_l, vt8_y, vt8_q = score_raw_logits(fp8_model, vision_test, batch_size=batch_size)
        fp8_res["vision_test"] = {
            "existing_fallback_text_cal": compute_prob_metrics(vt8_l, vt8_y, vt8_q, prev_text_cal),
            "bf16_fitted_transfer": compute_prob_metrics(vt8_l, vt8_y, vt8_q, vis_cal),
        }

        if has_audio and aud_cal is not None and omni_cal is not None:
            at8_l, at8_y, at8_q = score_raw_logits(fp8_model, audio_test, batch_size=max(8, batch_size // 2))
            fp8_res["audio_test"] = {
                "existing_fallback_text_cal": compute_prob_metrics(at8_l, at8_y, at8_q, prev_text_cal),
                "bf16_fitted_transfer": compute_prob_metrics(at8_l, at8_y, at8_q, aud_cal),
            }
            ot8_l, ot8_y, ot8_q = score_raw_logits(fp8_model, omni_test, batch_size=max(8, batch_size // 2))
            fp8_res["omni_av_test"] = {
                "existing_fallback_text_cal": compute_prob_metrics(ot8_l, ot8_y, ot8_q, prev_text_cal),
                "bf16_fitted_transfer": compute_prob_metrics(ot8_l, ot8_y, ot8_q, omni_cal),
            }

        report["fp8_transfer_parity"] = fp8_res
        del fp8_model
        gc.collect()
        torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.time() - t0, 2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit & validate VL v2.1 and Omni v2.1 calibration thermometers.")
    ap.add_argument("--bucket-dir", type=Path, default=Path.home() / "bucket")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "bucket/calibration/mm_v21_calibration_20261201")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--text-max-rows", type=int, default=2000)
    ap.add_argument("--pope-n", type=int, default=800)
    ap.add_argument("--aokvqa-n", type=int, default=800)
    ap.add_argument("--ai2d-n", type=int, default=600)
    ap.add_argument("--adb-n", type=int, default=1000)
    ap.add_argument("--esc50-n", type=int, default=400)
    ap.add_argument("--av-pairs", type=int, default=240)
    ap.add_argument("--models", nargs="+", default=["vl", "omni"], choices=["vl", "omni"])
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_cal_dir = args.bucket_dir / "eval_cal"

    print("[data] Parsing text eval_cal splits...", flush=True)
    text_fit = parse_eval_cal_parquet(eval_cal_dir / "v11_ood_cal.parquet", max_rows=0)
    text_eval_splits = {
        "v11_val_balanced": parse_eval_cal_parquet(eval_cal_dir / "v11_val_balanced.parquet", max_rows=args.text_max_rows),
        "amber_gold_val": parse_eval_cal_parquet(eval_cal_dir / "amber_gold_val.parquet", max_rows=args.text_max_rows),
        "public_core_val": parse_eval_cal_parquet(eval_cal_dir / "public_core_val.parquet", max_rows=args.text_max_rows),
        "when2call_pref_val": parse_eval_cal_parquet(eval_cal_dir / "when2call_pref_val.parquet", max_rows=0),
        "nli_144_confirmation": parse_eval_cal_parquet(eval_cal_dir / "nli_144_confirmation.parquet", max_rows=0),
        "routing_cal": parse_eval_cal_parquet(eval_cal_dir / "routing_cal.parquet", max_rows=0),
    }
    print(
        f"[data] Text fit={len(text_fit)} | evals="
        + ", ".join(f"{k}:{len(v)}" for k, v in text_eval_splits.items()),
        flush=True,
    )

    print("[data] Building image-disjoint vision fit/test splits...", flush=True)
    vision_fit, vision_test = build_vision_splits(
        pope_n=args.pope_n, aokvqa_n=args.aokvqa_n, ai2d_n=args.ai2d_n
    )
    print(f"[data] Vision fit={len(vision_fit)} | test={len(vision_test)}", flush=True)

    audio_fit: list[dict[str, Any]] = []
    audio_test: list[dict[str, Any]] = []
    omni_fit: list[dict[str, Any]] = []
    omni_test: list[dict[str, Any]] = []
    if "omni" in args.models:
        print("[data] Building audio-disjoint audio fit/test splits...", flush=True)
        audio_fit, audio_test = build_audio_splits(adb_max_rows=args.adb_n, esc50_n=args.esc50_n)
        print(f"[data] Audio fit={len(audio_fit)} | test={len(audio_test)}", flush=True)
        print("[data] Building image+audio-disjoint AV fit/test splits...", flush=True)
        omni_fit, omni_test = build_omni_av_splits(
            vision_fit, vision_test, audio_fit, audio_test, pairs_per_split=args.av_pairs
        )
        print(f"[data] Omni AV fit={len(omni_fit)} | test={len(omni_test)}", flush=True)

    all_reports: dict[str, Any] = {}

    if "vl" in args.models:
        vl_rep = evaluate_model_calibration(
            name="herb-240m-vl-v2.1",
            bf16_dir=args.bucket_dir / "r1_vl_archive_20261130/stage_vl_v21_bf16",
            fp8_dir=args.bucket_dir / "r1_vl_archive_20261130/stage_vl_v21_fp8",
            has_audio=False,
            eval_cal_dir=eval_cal_dir,
            vision_fit=vision_fit,
            vision_test=vision_test,
            audio_fit=[],
            audio_test=[],
            omni_fit=[],
            omni_test=[],
            text_fit=text_fit,
            text_eval_splits=text_eval_splits,
            batch_size=args.batch_size,
        )
        out_p = args.out_dir / "vl_v21_calibration_receipt.json"
        out_p.write_text(json.dumps(vl_rep, indent=2) + "\n", encoding="utf-8")
        print(f"[done] Wrote {out_p}", flush=True)
        all_reports["vl_v21"] = vl_rep

    if "omni" in args.models:
        omni_rep = evaluate_model_calibration(
            name="herb-omni-v2.1",
            bf16_dir=args.bucket_dir / "r3_omni_archive_20261130/stage_omni_v21_bf16",
            fp8_dir=args.bucket_dir / "r3_omni_archive_20261130/stage_omni_v21_fp8",
            has_audio=True,
            eval_cal_dir=eval_cal_dir,
            vision_fit=vision_fit,
            vision_test=vision_test,
            audio_fit=audio_fit,
            audio_test=audio_test,
            omni_fit=omni_fit,
            omni_test=omni_test,
            text_fit=text_fit,
            text_eval_splits=text_eval_splits,
            batch_size=args.batch_size,
        )
        out_p = args.out_dir / "omni_v21_calibration_receipt.json"
        out_p.write_text(json.dumps(omni_rep, indent=2) + "\n", encoding="utf-8")
        print(f"[done] Wrote {out_p}", flush=True)
        all_reports["omni_v21"] = omni_rep

    summary_p = args.out_dir / "mm_v21_calibration_summary.json"
    summary_p.write_text(json.dumps(all_reports, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Wrote {summary_p}", flush=True)


if __name__ == "__main__":
    main()
