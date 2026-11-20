"""Typed decision runtime response formatter (SPEC.md Runtime Contract + unsloth_engine.py fix).

Enforces:
  - Explicit rejection of all-zero or non-finite vectors (never turns zero mass into uniform!)
  - Deterministic tie-breaking with explicit `tie_detected` flag
  - Noul: finite probability in [0, 1] (values near 0 represent confident negatives)
  - Choice: semantic option IDs, full normalized distribution, selected ID, and documented
    concentration statistic (`confidence_semantics = "distribution_max_prob_not_empirical_accuracy"`)
  - Score: preserved rubric order, per-level probabilities, expected level, SEPARATE modal level,
    legend, and documented confidence (fixing the unsloth_engine.py score -> choice fallthrough bug)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from testforge.core.types import PrimitiveKind


def format_typed_decision_response(
    kind: PrimitiveKind,
    probs: Sequence[float],
    options: Sequence[str] | None = None,
    *,
    question_id: str | None = None,
    option_ids: Sequence[str] | None = None,
    unsupported_reason: str | None = None,
) -> dict[str, Any]:
    """Formats model probabilities into canonical typed decision API responses."""
    base: dict[str, Any] = {"type": kind, "supported": True, "unsupported_reason": None}
    if question_id is not None:
        base["qid"] = question_id

    if unsupported_reason:
        base["supported"] = False
        base["unsupported_reason"] = unsupported_reason
        return base

    if len(probs) == 0 or any(not math.isfinite(float(x)) for x in probs):
        base["supported"] = False
        base["unsupported_reason"] = "non_finite_or_empty_probabilities"
        return base

    p = np.asarray(probs, dtype=np.float64)
    if np.any(p < -1e-9):
        base["supported"] = False
        base["unsupported_reason"] = "negative_probability"
        return base
    p = np.maximum(p, 0.0)
    tot = float(np.sum(p))
    if tot <= 1e-12:
        # SPEC: Never turn an all-zero vector into a fake uniform distribution!
        base["supported"] = False
        base["unsupported_reason"] = "all_zero_mass_quarantined"
        return base
    p = p / tot

    K = len(p)
    labels = list(options) if options is not None else [str(i) for i in range(K)]
    sem_ids = list(option_ids) if option_ids is not None else labels
    max_val = float(np.max(p))
    # Deterministic tie-breaking: smallest canonical index matching max_val within 1e-12
    tied_indices = [i for i, val in enumerate(p) if abs(float(val) - max_val) <= 1e-12]
    top_idx = tied_indices[0]
    tie_detected = len(tied_indices) > 1

    # Normalized entropy concentration in [0, 1] (distinct from empirical accuracy!)
    norm_ent = (
        -sum(float(x) * math.log(float(x)) for x in p if float(x) > 1e-12) / math.log(K)
        if K > 1
        else 0.0
    )
    concentration = max(0.0, min(1.0, 1.0 - norm_ent))

    if kind == "noul":
        if K != 2:
            raise ValueError(f"noul expects K=2 probabilities, got {K}")
        p_yes = float(p[1])
        p_no = float(p[0])
        base.update(
            {
                "answer": bool(top_idx == 1),
                "probability_yes": p_yes,
                "probability_no": p_no,
                "confidence": max(p_yes, p_no),
                "confident_negative": bool(p_yes <= 0.15),
                "tie_detected": tie_detected,
            }
        )
        return base

    if kind == "score":
        levels = np.arange(K, dtype=np.float64)
        exp_score = float(np.sum(p * levels))
        base.update(
            {
                "level_index": top_idx,
                "modal_level_index": top_idx,
                "level_label": labels[top_idx] if top_idx < len(labels) else str(top_idx),
                "expected_level": exp_score,
                "legend": {str(i): labels[i] for i in range(K)},
                "level_probabilities": {str(i): float(p[i]) for i in range(K)},
                "probabilities": [float(x) for x in p.tolist()],
                "confidence": float(p[top_idx]),
                "concentration": round(concentration, 6),
                "tie_detected": tie_detected,
            }
        )
        return base

    if kind == "choice":
        base.update(
            {
                "selected_index": top_idx,
                "selected_id": sem_ids[top_idx] if top_idx < len(sem_ids) else str(top_idx),
                "selected_option": labels[top_idx] if top_idx < len(labels) else str(top_idx),
                "option_probabilities": {sem_ids[i]: float(p[i]) for i in range(K)},
                "probabilities": [float(x) for x in p.tolist()],
                "confidence": float(p[top_idx]),
                "concentration": round(concentration, 6),
                "confidence_semantics": "distribution_max_prob_not_empirical_accuracy",
                "tie_detected": tie_detected,
            }
        )
        return base

    raise ValueError(f"Unsupported typed decision kind: {kind}")
