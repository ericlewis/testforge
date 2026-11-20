"""Gate 0 Zero-Retraining Forensic Probe Runner (Step 14,586 EMA or any baseline checkpoint).

Executes all three inference-only diagnostic probes and emits structured JSON + Markdown:
  - Probe 1 (Finance 20-way cyclic rotations, shifts 0, 5, 10, 15): decouples physical-slot
    degradation from canonical-label difficulty and logs Flip Rate, Slot RStd, and 4-rot ensemble.
  - Probe 2 (CEFR zero-shot debiasing): compares production-safe Contextual Calibration
    (state="" / "N/A") against Batch Calibration (explicitly marked balanced_prior_only=True),
    emitting full 6x6 confusion matrices, gold vs predicted marginals, Argmax/Expected MAE, RPS, KL.
  - Probe 3 (Per-cardinality & 6-param temperature oracle): fits FP64 L-BFGS temperatures on
    `mix_development` and evaluates on target audit panels without modifying weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from testforge.calibration.calibrator import (
    LogCardinalityTemperatureCalibrator,
    batch_debias_logits,
    contextual_debias_logits,
)
from testforge.calibration.metrics import (
    compute_cyclic_rotation_diagnostics,
    confusion_matrix_np,
    evaluate_predictions,
)
from testforge.core.types import TYPE_SCORE, softmax_np


def run_gate0_forensics(
    *,
    finance_canonical_probs_by_shift: dict[int, np.ndarray],
    finance_gold_indices: np.ndarray,
    cefr_logits: np.ndarray,
    cefr_gold_indices: np.ndarray,
    cefr_content_free_logits: np.ndarray,
    dev_logits: Sequence[Sequence[float]],
    dev_targets: Sequence[Sequence[float]],
    dev_q_types: Sequence[int],
    eval_logits: Sequence[Sequence[float]],
    eval_targets: Sequence[Sequence[float]],
    eval_q_types: Sequence[int],
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Runs all 3 Gate 0 probes in FP64 and optionally writes JSON + cached logits to `out_dir`."""
    # Probe 1: Finance 20-way cyclic rotations
    probe1 = compute_cyclic_rotation_diagnostics(
        canonical_probs_by_shift=finance_canonical_probs_by_shift,
        gold_indices=finance_gold_indices,
        bucket_size=5,
    )

    # Probe 2: CEFR Contextual vs. Batch Calibration
    cefr_z = np.asarray(cefr_logits, dtype=np.float64)
    cefr_g = np.asarray(cefr_gold_indices, dtype=np.int64)
    K_cefr = cefr_z.shape[1]
    cefr_one_hot = np.eye(K_cefr, dtype=np.float64)[cefr_g]
    score_types = [TYPE_SCORE] * len(cefr_g)

    p_raw = softmax_np(cefr_z, axis=-1)
    p_ctx = softmax_np(contextual_debias_logits(cefr_z, cefr_content_free_logits), axis=-1)
    p_bat = softmax_np(batch_debias_logits(cefr_z, balanced_prior_only=True), axis=-1)

    def _cefr_block(p: np.ndarray) -> dict[str, Any]:
        preds = np.argmax(p, axis=-1)
        m = evaluate_predictions(p.tolist(), cefr_one_hot.tolist(), q_types=score_types)
        m["pred_marginals"] = [round(float(x), 4) for x in np.bincount(preds, minlength=K_cefr) / len(preds)]
        m["gold_marginals"] = [round(float(x), 4) for x in np.bincount(cefr_g, minlength=K_cefr) / len(cefr_g)]
        m["confusion_matrix"] = confusion_matrix_np(cefr_g.tolist(), preds.tolist(), K_cefr).tolist()
        return m

    probe2 = {
        "raw": _cefr_block(p_raw),
        "contextual_calibration": _cefr_block(p_ctx),
        "batch_calibration_balanced_only": _cefr_block(p_bat),
    }

    # Probe 3: Per-cardinality & 6-param log T(type, K) temperature oracle fitted on dev
    cal = LogCardinalityTemperatureCalibrator()
    fit_summary = cal.fit(dev_logits, dev_targets, dev_q_types)

    raw_eval_probs = [softmax_np(np.asarray(z, dtype=np.float64)).tolist() for z in eval_logits]
    cal_eval_probs = [cal.calibrate_probs(z, qt).tolist() for z, qt in zip(eval_logits, eval_q_types)]

    probe3 = {
        "calibrator_fit_on_dev": fit_summary,
        "calibrator_params": cal.to_dict(),
        "eval_before_calibration": evaluate_predictions(raw_eval_probs, eval_targets, q_types=eval_q_types),
        "eval_after_6param_calibration": evaluate_predictions(cal_eval_probs, eval_targets, q_types=eval_q_types),
    }

    report = {
        "probe1_finance_cyclic": probe1,
        "probe2_cefr_debiasing": probe2,
        "probe3_temperature_oracle": probe3,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "gate0_forensics_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            out_p / "gate0_logits_cache.npz",
            cefr_logits=cefr_z,
            cefr_gold=cefr_g,
            cefr_content_free_logits=np.asarray(cefr_content_free_logits, dtype=np.float64),
        )

    return report
