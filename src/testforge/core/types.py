"""Canonical typed-decision IR, proper scoring primitives, and canonical EMNLP 2026 W-Clip."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Literal, Sequence

import numpy as np

PrimitiveKind = Literal["noul", "choice", "score"]

TYPE_CHOICE = 0
TYPE_SCORE = 1
TYPE_NOUL = 2

KIND_TO_TYPE_ID: dict[str, int] = {
    "choice": TYPE_CHOICE,
    "score": TYPE_SCORE,
    "noul": TYPE_NOUL,
}
TYPE_ID_TO_KIND: dict[int, PrimitiveKind] = {
    TYPE_CHOICE: "choice",
    TYPE_SCORE: "score",
    TYPE_NOUL: "noul",
}


class RowMode(IntEnum):
    """Supervision mode for unified supervised + offline bandit RLCD training."""

    SUPERVISED_GOLD = 0
    BANDIT_ACTION = 1
    BANDIT_CUTPOINT = 2
    BANDIT_UTILITY = 3


@dataclass
class OptionSpec:
    id: str
    label: str
    description: str = ""


@dataclass
class DecisionQuestion:
    qid: str
    kind: PrimitiveKind
    prompt: str
    options: list[OptionSpec]
    target_probs: list[float]
    negated_prompt: str | None = None
    gold_index: int | None = None
    row_mode: int = int(RowMode.SUPERVISED_GOLD)
    # Epistemic / aleatoric telemetry from System-2 marginalization
    total_entropy: float = 0.0
    aleatoric_entropy: float = 0.0
    epistemic_jsd: float = 0.0
    # Optional Day-2 bandit / receipt fields
    ref_logits: list[float] | None = None
    action: int | None = None
    propensity: float | None = None
    outcome: float | None = None
    # Zero-mass / partial-score quarantine flags (SPEC: never turn zero mass into uniform!)
    score_complete: bool = True
    quarantined: bool = False
    quarantine_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def type_id(self) -> int:
        return KIND_TO_TYPE_ID[self.kind]

    @property
    def eligible_soft_target(self) -> bool:
        return (
            not self.quarantined
            and self.score_complete
            and len(self.target_probs) == len(self.options)
            and len(self.options) >= 2
            and all(math.isfinite(p) and p >= 0.0 for p in self.target_probs)
            and abs(sum(self.target_probs) - 1.0) <= 1e-4
        )

    def normalize_(self, *, allow_uniform_fallback: bool = False) -> "DecisionQuestion":
        n = len(self.options)
        if n == 0:
            self.target_probs = []
            self.score_complete = False
            self.quarantined = True
            self.quarantine_reason = "empty_options"
            return self
        if any(not math.isfinite(float(p)) for p in self.target_probs) or len(self.target_probs) != n:
            self.target_probs = []
            self.score_complete = False
            self.quarantined = True
            self.quarantine_reason = "non_finite_or_length_mismatch"
            return self
        tot = sum(max(0.0, float(p)) for p in self.target_probs)
        if tot <= 1e-12:
            if allow_uniform_fallback:
                self.target_probs = [1.0 / n] * n
            else:
                # SPEC / IMPLEMENTATION: Quarantine zero-mass rows — never fabricate uniform targets!
                self.target_probs = []
                self.score_complete = False
                self.quarantined = True
                self.quarantine_reason = "all_zero_mass"
        else:
            self.target_probs = [max(0.0, float(p)) / tot for p in self.target_probs]
        return self


@dataclass
class WorkflowRecord:
    record_id: str
    family_id: str  # Shared across seed + all counterfactual/flywheel variants
    workflow_id: str
    schema_fingerprint: str
    state: str
    questions: list[DecisionQuestion]
    variant: str = "seed"  # "seed" | "cf_flip" | "cf_ambiguous" | "flywheel_flip" | "flywheel_ambiguous"
    source_artifact_id: str = ""
    source_family: str = "schemalab"
    task: str = ""
    est_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "WorkflowRecord":
        questions = []
        for qd in obj.get("questions", []):
            opts = [OptionSpec(**o) if isinstance(o, dict) else o for o in qd.get("options", [])]
            qd_copy = dict(qd)
            qd_copy["options"] = opts
            questions.append(DecisionQuestion(**qd_copy))
        obj_copy = dict(obj)
        obj_copy["questions"] = questions
        return cls(**obj_copy)


@dataclass
class DecisionConfig:
    """Serialized alongside checkpoints for strict backward/forward compatibility."""

    backbone_id: str = "ericlewis/ultrabert-150m-reranker"
    model_type: str = "ultrabert"
    sequence: Literal["tree", "tree_causal", "lm_head", "sequential", "shared_flat"] = "tree"
    layout: Literal["state_first", "qo_first", "q_state_o"] = "state_first"
    head_type: Literal["hybrid_sab", "cosine", "native_cosine", "amber_mlp", "lm_head"] = "hybrid_sab"
    head_width: int = 384
    sab_heads: int = 6
    sab_ffn: int = 768
    scalar_mix_stride: int = 1
    scalar_mix_layer_indices: list[int] | None = None
    use_scalar_mix: bool = True
    per_type_scalar_mix: bool = False
    aux_gold_head: bool = False
    use_input_norm: bool = False
    use_listwise_centering: bool = False
    allow_state_to_single_q: bool = False
    compact_option_render: bool = True
    render_format: Literal["lean_start", "compact", "plain"] = "lean_start"
    noul_mask_verbalizer: bool = False
    noul_mask_probe: str = " Answer: <|mask|>"
    noul_true_token_ids: list[int] = field(default_factory=list)
    noul_false_token_ids: list[int] = field(default_factory=list)
    mlm_prediction_head_size: int | None = None
    mlm_cls_source: str | None = None
    mlm_uses_untied_cls: bool = False
    max_seq_len: int = 4096
    pad_multiple: int = 128
    flex_block_size: int = 64
    # Fitted 6-parameter log T(type, K) = a_type + b_type * log(K/2)
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


# -----------------------------------------------------------------------------
# Pure-Python / NumPy Proper Scoring & Canonical W-Clip Primitives
# -----------------------------------------------------------------------------

def entropy(probs: Sequence[float]) -> float:
    return -sum(float(p) * math.log(float(p)) for p in probs if float(p) > 1e-12)


def kl_divergence(target: Sequence[float], pred: Sequence[float], eps: float = 1e-12) -> float:
    """Numerically stable, term-wise non-negative discrete Forward KL(target || pred)."""
    q_raw = [max(0.0, float(q)) for q in target]
    p_raw = [max(0.0, float(p)) for p in pred]
    q_sum = math.fsum(q_raw)
    p_sum = math.fsum(p_raw)
    q_norm = [q / q_sum for q in q_raw] if q_sum > 0.0 else q_raw
    p_norm = [p / p_sum for p in p_raw] if p_sum > 0.0 else p_raw

    terms: list[float] = []
    for q, p in zip(q_norm, p_norm):
        if q <= 1e-12:
            if p > 0.0:
                terms.append(p)
            continue
        p_safe = max(p, eps)
        r = (p_safe - q) / q
        if abs(r) <= 0.05:
            u = math.log1p(r)
            g = (u * u) * (0.5 + u * (1.0 / 6.0 + u * (1.0 / 24.0 + u * (1.0 / 120.0 + u / 720.0))))
            terms.append(q * g)
        else:
            terms.append((p_safe - q) - q * math.log(p_safe / q))
    return max(0.0, math.fsum(terms))


def brier_score(pred: Sequence[float], target: Sequence[float]) -> float:
    return sum((float(p) - float(y)) ** 2 for p, y in zip(pred, target))


def rps_score(pred: Sequence[float], target: Sequence[float]) -> float:
    """Exact strictly proper Ranked Probability Score (Epstein, 1969)."""
    k = len(pred)
    if k <= 1:
        return 0.0
    cdf_p = 0.0
    cdf_y = 0.0
    acc = 0.0
    for j in range(k - 1):
        cdf_p += float(pred[j])
        cdf_y += float(target[j])
        diff = cdf_p - cdf_y
        acc += diff * diff
    return acc / float(k - 1)


def softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def apply_wclip_np(
    teacher_probs: Sequence[float],
    gold_probs: Sequence[float] | None = None,
    gold_index: int | None = None,
    eta: float = 0.50,
    margin_scale: float = 0.70,
    hard_entropy_tol: float = 1e-4,
) -> tuple[list[float], bool, float]:
    """
    Canonical EMNLP 2026 Wrong-Mass Clipping (W-Clip):
      - Fires ONLY on verified hard-label targets (H(y) <= hard_entropy_tol)
        when teacher top-1 k* contradicts verified gold index y.
      - delta = min(eta * p_T(k*), margin_scale * (p_T(k*) - p_T(y))).
      - Moves delta strictly from k* -> y, preserving all non-involved neighbor odds.
      - Never clips genuine soft-target rows (H(y) > hard_entropy_tol).
    """
    probs = [max(0.0, float(p)) for p in teacher_probs]
    tot = sum(probs)
    k = len(probs)
    if k == 0 or tot <= 1e-12:
        return [], False, 0.0
    probs = [p / tot for p in probs]

    # Determine verified hard gold index
    resolved_gold: int | None = None
    if gold_probs is not None:
        g_tot = sum(max(0.0, float(x)) for x in gold_probs)
        if g_tot <= 1e-12 or len(gold_probs) != k:
            return probs, False, 0.0
        g_norm = [max(0.0, float(x)) / g_tot for x in gold_probs]
        if entropy(g_norm) > hard_entropy_tol:
            return probs, False, 0.0
        resolved_gold = max(range(k), key=lambda i: g_norm[i])
    elif gold_index is not None and 0 <= gold_index < k:
        resolved_gold = int(gold_index)

    if resolved_gold is None:
        return probs, False, 0.0

    k_star = max(range(k), key=lambda i: probs[i])
    if k_star == resolved_gold:
        return probs, False, 0.0

    margin = max(0.0, probs[k_star] - probs[resolved_gold])
    if margin <= 0.0:
        return probs, False, 0.0

    delta = min(float(eta) * probs[k_star], float(margin_scale) * margin)
    probs[k_star] = max(0.0, probs[k_star] - delta)
    probs[resolved_gold] = probs[resolved_gold] + delta
    renorm = sum(probs)
    if renorm > 1e-12:
        probs = [p / renorm for p in probs]
    return probs, True, float(delta)


def compute_schema_fingerprint(questions: Sequence[DecisionQuestion]) -> str:
    sig = [
        (q.kind, q.prompt.strip().lower(), tuple(o.label.strip().lower() for o in q.options))
        for q in questions
    ]
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode("utf-8")).hexdigest()[:16]
