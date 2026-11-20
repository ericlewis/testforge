"""Four distinct identities, probability semantics, Sev visibility accounting & Bayes expected-cost action selection."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist

TargetSemantics = Literal[
    "audited_fact",
    "reviewer_consensus",
    "empirical_outcome",
    "teacher_estimate",
]

EvidenceSource = Literal[
    "audited_record",
    "human_judgment",
    "deterministic_code",
    "teacher_sample",
    "teacher_timeout",
]

TriageDisposition = Literal[
    "open",
    "ambiguous_question",
    "missing_evidence",
    "renderer_issue",
    "threshold_issue",
    "deterministic_code_fix",
    "capability_gap",
]

VALID_TARGET_SEMANTICS: tuple[str, ...] = (
    "audited_fact",
    "reviewer_consensus",
    "empirical_outcome",
    "teacher_estimate",
)
VALID_EVIDENCE_SOURCES: tuple[str, ...] = (
    "audited_record",
    "human_judgment",
    "deterministic_code",
    "teacher_sample",
    "teacher_timeout",
)
VALID_TRIAGE_DISPOSITIONS: tuple[str, ...] = (
    "open",
    "ambiguous_question",
    "missing_evidence",
    "renderer_issue",
    "threshold_issue",
    "deterministic_code_fix",
    "capability_gap",
)

_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


# -----------------------------------------------------------------------------
# 1. Four Distinct Canonical Identities (Family != State != Schema != Decision)
# -----------------------------------------------------------------------------

def compute_source_family_id(origin: str, family_slug: str) -> str:
    """Protects evaluation splits — reserved BEFORE generating any counterfactual variants."""
    raw = f"{origin.strip().lower()}::{family_slug.strip().lower()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    clean_slug = re.sub(r"[^a-z0-9_-]+", "_", family_slug.strip().lower()).strip("_")[:24] or "fam"
    return f"fam_{clean_slug}_{digest}"


def compute_visible_state_id(visible_state: str | Mapping[str, Any]) -> str:
    """Identifies the exact visible state text; multiple questions on one state remain distinct."""
    if isinstance(visible_state, Mapping):
        canonical = json.dumps(visible_state, sort_keys=True, ensure_ascii=False)
    else:
        canonical = _norm_text(str(visible_state))
    return "st_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_question_schema_id(
    kind: str,
    prompt: str,
    option_labels: Sequence[str],
    target_semantics: TargetSemantics,
) -> str:
    """Identifies one typed question schema including its declared target_semantics."""
    sig = {
        "kind": kind.strip().lower(),
        "prompt": _norm_text(prompt),
        "options": [_norm_text(o) for o in option_labels],
        "target_semantics": target_semantics,
    }
    return "qs_" + hashlib.sha256(json.dumps(sig, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compute_decision_id(
    visible_state_id: str,
    question_schema_id: str,
    target_semantics: TargetSemantics,
) -> str:
    """Identifies a full labeled decision for training deduplication (without collapsing other questions on the state)."""
    raw = f"{visible_state_id}::{question_schema_id}::{target_semantics}"
    return "dec_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# -----------------------------------------------------------------------------
# 2. Mandatory Visibility & Truncation Accounting (Sev Finding)
# -----------------------------------------------------------------------------

@dataclass
class OptionVisibility:
    qid: str
    option_id: str
    label: str
    total_tokens: int
    visible_tokens: int
    truncated: bool


@dataclass
class VisibilityReport:
    max_seq_tokens: int
    max_option_tokens: int
    state_total_tokens: int
    state_visible_tokens: int
    state_coverage_frac: float
    state_truncated: bool
    options_total: int
    options_truncated: int
    any_truncated: bool
    option_details: list[OptionVisibility] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _approx_tokens(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    return max(1, int(round(len(s.split()) * 1.3)))


def compute_visibility_report(
    state_text: str,
    rendered_questions: Sequence[dict[str, Any]],
    *,
    max_seq_tokens: int = 4096,
    max_option_tokens: int = 512,
) -> VisibilityReport:
    """
    Accounts for which state text and option definitions actually reached the model.
    Enforces the Sev finding: never silently score a request after losing option text or key state.
    """
    opt_details: list[OptionVisibility] = []
    warnings: list[str] = []
    total_qo_tokens = 0
    opt_trunc_count = 0

    for q in rendered_questions:
        qid = str(q.get("qid", "q"))
        q_toks = _approx_tokens(str(q.get("prompt", "")))
        total_qo_tokens += q_toks
        for opt in q.get("options", []):
            oid = str(opt.get("id", ""))
            lbl = str(opt.get("label", ""))
            rendered = str(opt.get("rendered") or f"{lbl}: {opt.get('description', '')}")
            otoks = _approx_tokens(rendered)
            vis = min(otoks, max_option_tokens)
            trunc = otoks > max_option_tokens
            if trunc:
                opt_trunc_count += 1
                warnings.append(
                    f"Option '{qid}.{oid}' ({otoks} tok) exceeded max_option_tokens={max_option_tokens}."
                )
            total_qo_tokens += vis
            opt_details.append(
                OptionVisibility(
                    qid=qid,
                    option_id=oid,
                    label=lbl,
                    total_tokens=otoks,
                    visible_tokens=vis,
                    truncated=trunc,
                )
            )

    state_toks = _approx_tokens(state_text)
    avail_for_state = max(0, max_seq_tokens - total_qo_tokens)
    state_vis = min(state_toks, avail_for_state)
    state_trunc = state_toks > avail_for_state
    if state_trunc:
        warnings.append(
            f"State truncated: {state_vis}/{state_toks} tokens visible after reserving {total_qo_tokens} Q+O tokens."
        )
    if total_qo_tokens > max_seq_tokens:
        warnings.append(
            f"Questions + Options ({total_qo_tokens} tok) exceeded max_seq_tokens={max_seq_tokens}; slice menu."
        )

    cov = 1.0 if state_toks == 0 else round(float(state_vis) / float(state_toks), 4)
    return VisibilityReport(
        max_seq_tokens=max_seq_tokens,
        max_option_tokens=max_option_tokens,
        state_total_tokens=state_toks,
        state_visible_tokens=state_vis,
        state_coverage_frac=cov,
        state_truncated=state_trunc,
        options_total=len(opt_details),
        options_truncated=opt_trunc_count,
        any_truncated=bool(state_trunc or opt_trunc_count > 0 or total_qo_tokens > max_seq_tokens),
        option_details=opt_details,
        warnings=warnings,
    )


# -----------------------------------------------------------------------------
# 3. Bayes-Optimal Expected-Cost Action Selector (No RL Needed for Known Costs)
# -----------------------------------------------------------------------------

def select_min_expected_cost_action(
    probs: Sequence[float],
    cost_matrix: Mapping[str, Sequence[float]],
    *,
    insufficient_evidence: bool = False,
    escalation_action: str = "escalate_review",
) -> dict[str, Any]:
    """
    Executes Bayes-optimal decision theory directly over calibrated probabilities:
        a* = argmin_a sum_y p(y | x) * C(a, y)
    Routes immediately to `escalation_action` if `insufficient_evidence=True`.
    """
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    tot = float(p.sum())
    p = p / tot if tot > 1e-12 else np.full(len(probs), 1.0 / max(1, len(probs)))

    expected_costs: dict[str, float] = {}
    for action_name, row in cost_matrix.items():
        if len(row) != len(p):
            raise ValueError(
                f"Cost row for action '{action_name}' has len {len(row)}, expected {len(p)}"
            )
        expected_costs[action_name] = round(float(np.dot(p, np.asarray(row, dtype=np.float64))), 6)

    if insufficient_evidence and escalation_action in expected_costs:
        chosen = escalation_action
        reason = "insufficient_evidence_override"
    else:
        chosen = min(expected_costs.keys(), key=lambda a: expected_costs[a])
        reason = "bayes_min_expected_cost"

    return {
        "action": chosen,
        "reason": reason,
        "expected_costs": expected_costs,
        "chosen_expected_cost": expected_costs[chosen],
    }


# -----------------------------------------------------------------------------
# 4. Readout Receipt Provenance, Offline Geometric Pooling & Exact Binomial Risk
# -----------------------------------------------------------------------------

ScoreAvailability = Literal["complete", "partial_top_logprobs", "missing_all"]
ReadoutMethod = Literal[
    "native_fixed_menu",
    "geometric_rotation_pool",
    "arithmetic_rotation_pool",
    "causal_lm_token_logprobs",
]


@dataclass
class ReadoutReceipt:
    """
    Complete provenance receipt emitted per workflow observation (AnyJev + SPEC.md):
      Answers "Where did this probability come from?" with zero hidden cross-request state.
    """

    engine_revision: str
    release_id: str
    renderer_version: str
    presented_semantic_option_ids: dict[str, list[str]]
    score_availability: ScoreAvailability
    eligible_soft_target: bool
    readout_method: ReadoutMethod = "native_fixed_menu"
    prior_revision: str | None = None  # None by default; forbid running batch prior on replay
    num_reads: int = 1
    fallback_used: bool = False
    elapsed_ms: float = 0.0
    proposed_route: str = ""
    unsupported_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def arithmetic_pool_probs(aligned_probs_list: Sequence[Sequence[float]]) -> list[float]:
    """Averages aligned probability distributions across unordered Choice menu rotations."""
    arr = np.asarray(aligned_probs_list, dtype=np.float64)
    mean_p = np.mean(arr, axis=0)
    tot = float(np.sum(mean_p))
    return (mean_p / max(tot, 1e-12)).tolist()


def geometric_pool_probs(aligned_probs_list: Sequence[Sequence[float]], eps: float = 1e-12) -> list[float]:
    """
    Offline Choice-only geometric pooling (AnyJev permute.py): averages aligned log-probs and
    applies softmax (equivalent to normalized geometric mean). Never apply to ordered Score menus.
    """
    arr = np.asarray(aligned_probs_list, dtype=np.float64)
    mean_log = np.mean(np.log(np.maximum(arr, eps)), axis=0)
    mean_log = mean_log - np.max(mean_log)
    exps = np.exp(mean_log)
    return (exps / np.sum(exps)).tolist()


def exact_binomial_risk_ucb(
    n_errors: int,
    n_total: int,
    *,
    confidence: float = 0.95,
) -> float:
    """One-sided exact Clopper-Pearson binomial upper confidence bound on error rate."""
    if n_total <= 0:
        return 1.0
    if n_errors >= n_total:
        return 1.0
    return float(beta_dist.ppf(confidence, n_errors + 1, n_total - n_errors))


def min_independent_samples_for_risk_bound(
    max_risk: float = 0.02,
    *,
    confidence: float = 0.95,
) -> int:
    """
    Minimum independent representative auto-verifications needed EVEN AT ZERO ERRORS
    to certify error rate < max_risk at one-sided `confidence`:
        (1 - max_risk)^n <= 1 - confidence  =>  n = ceil(ln(1 - confidence) / ln(1 - max_risk))
    For max_risk=0.02, confidence=0.95 -> n = 149!
    """
    if not (0.0 < max_risk < 1.0) or not (0.0 < confidence < 1.0):
        raise ValueError("max_risk and confidence must lie in (0, 1)")
    return int(math.ceil(math.log(1.0 - confidence) / math.log(1.0 - max_risk)))
