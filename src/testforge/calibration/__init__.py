"""Transferable 3-layer calibration, zero-shot debiasing, LTT thresholds, O(K) RPS conformal sets & metrics."""

from testforge.calibration.calibrator import (
    LearnThenTestCalibrator,
    LogCardinalityTemperatureCalibrator,
    RPSConformalOrdinalPredictor,
    batch_debias_logits,
    contextual_debias_logits,
)
from testforge.calibration.metrics import (
    bootstrap_metric_ci,
    compute_cyclic_rotation_diagnostics,
    compute_debiased_ece,
    compute_ece,
    compute_s_sentinel,
    compute_useful_automation,
    confusion_matrix_np,
    evaluate_predictions,
)

__all__ = [
    "LogCardinalityTemperatureCalibrator",
    "contextual_debias_logits",
    "batch_debias_logits",
    "LearnThenTestCalibrator",
    "RPSConformalOrdinalPredictor",
    "compute_ece",
    "compute_debiased_ece",
    "bootstrap_metric_ci",
    "compute_useful_automation",
    "compute_s_sentinel",
    "confusion_matrix_np",
    "evaluate_predictions",
    "compute_cyclic_rotation_diagnostics",
]
