"""Gate 4 Bounded Overnight Automated Research Orchestrator.

Enforces RSI-Jev-grade safety discipline for automated 2M-proxy research loops:
  1. ReadOnlyEvalBoundary: validates immutable eval paths & walled `mix_heldout` isolation.
  2. HypothesisLedger: append-only JSONL requiring falsifiable pre-registered hypotheses
     and rejecting duplicate dead hypotheses before touching GPUs.
  3. MultiMetricPromotionGate: requires EMA S_sentinel gain >= +0.004 with zero regression
     beyond tolerance on CEFR MAE, Finance top-1, per-K ECE, or throughput, and mandates
     a human `mix_heldout` audit every 10-15 promoted commits.
  4. Scoped mutation guardrails: forbids mutating eval scripts, FamilySplitLock, or firewalls.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

PROTECTED_FILE_PATTERNS: tuple[str, ...] = (
    "mix_heldout",
    "splits.lock.json",
    "firewall.py",
    "gate0_forensics.py",
    "metrics.py",
    "orchestrator.py",
)


class ReadOnlyEvalBoundary:
    """Validates that evaluation paths and walled held-out splits cannot be mutated by the loop."""

    def __init__(self, eval_root: str | Path, walled_filenames: Sequence[str] = ("mix_heldout",)):
        self.eval_root = Path(eval_root).resolve()
        self.walled_filenames = tuple(walled_filenames)

    def check_path_allowed_for_mutation(self, target_path: str | Path) -> tuple[bool, str]:
        resolved = Path(target_path).resolve()
        s = str(resolved).lower()
        if str(resolved).startswith(str(self.eval_root)):
            return False, f"Mutation inside immutable eval_root '{self.eval_root}' is forbidden."
        for pat in PROTECTED_FILE_PATTERNS:
            if pat.lower() in s:
                return False, f"Mutation of protected governance/eval file matching '{pat}' is forbidden."
        return True, "ok"

    def check_eval_root_readonly(self) -> bool:
        """Returns True if `eval_root` exists and is not world/owner-writable (or marked read-only)."""
        if not self.eval_root.exists():
            return False
        return not os.access(self.eval_root, os.W_OK)

    def check_walled_not_accessed(self, dataset_names: Sequence[str]) -> tuple[bool, str]:
        for ds in dataset_names:
            low = ds.lower()
            for walled in self.walled_filenames:
                if walled.lower() in low:
                    return False, f"Automated loop attempted to access walled dataset '{ds}'."
        return True, "ok"


@dataclass
class HypothesisRecord:
    hypothesis_id: str
    target_slice: str
    expected_delta: str
    patch_scope: dict[str, Any]
    rollback_rule: str
    status: str = "proposed"  # "proposed" | "promoted" | "rejected" | "aborted"
    created_ts: float = field(default_factory=time.time)
    metrics: dict[str, float] = field(default_factory=dict)
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint:
            canonical = json.dumps(
                {"target_slice": self.target_slice, "patch_scope": self.patch_scope},
                sort_keys=True,
            )
            self.fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class HypothesisLedger:
    """Append-only JSONL ledger preventing repeated failed hypotheses and recording every outcome."""

    def __init__(self, ledger_path: str | Path):
        self.ledger_path = Path(ledger_path)
        self.records: list[HypothesisRecord] = []
        if self.ledger_path.exists():
            with self.ledger_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(HypothesisRecord(**json.loads(line)))

    def is_duplicate_dead(self, candidate: HypothesisRecord) -> bool:
        return any(
            r.fingerprint == candidate.fingerprint and r.status in ("rejected", "aborted")
            for r in self.records
        )

    def append(self, rec: HypothesisRecord) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        self.records.append(rec)

    def promoted_count_since_last_audit(self) -> int:
        cnt = 0
        for r in reversed(self.records):
            if r.status == "human_heldout_audit":
                break
            if r.status == "promoted":
                cnt += 1
        return cnt


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reasons: list[str]
    require_human_heldout_audit: bool


class MultiMetricPromotionGate:
    """
    Strict promotion bar preventing single-seed noise chasing and sentinel overfitting:
      - EMA S_sentinel gain >= +0.004
      - Zero regression beyond tolerance on CEFR MAE, Finance top-1, per-K ECE, or throughput
      - Triggers mandatory human mix_heldout audit every `audit_every_n_promotions` commits
    """

    def __init__(
        self,
        min_sentinel_gain: float = 0.004,
        max_cefr_mae_regression: float = 0.015,
        max_finance_top1_drop: float = 0.005,
        max_ece_regression: float = 0.005,
        max_throughput_drop_frac: float = 0.05,
        audit_every_n_promotions: int = 12,
    ):
        self.min_sentinel_gain = float(min_sentinel_gain)
        self.max_cefr_mae_regression = float(max_cefr_mae_regression)
        self.max_finance_top1_drop = float(max_finance_top1_drop)
        self.max_ece_regression = float(max_ece_regression)
        self.max_throughput_drop_frac = float(max_throughput_drop_frac)
        self.audit_every_n_promotions = int(audit_every_n_promotions)

    def evaluate(
        self,
        baseline: dict[str, float],
        candidate: dict[str, float],
        *,
        promoted_since_last_audit: int = 0,
    ) -> PromotionDecision:
        reasons: list[str] = []
        delta_s = candidate.get("s_sentinel", 0.0) - baseline.get("s_sentinel", 0.0)
        if delta_s < self.min_sentinel_gain:
            reasons.append(f"EMA S_sentinel delta {delta_s:+.4f} < required +{self.min_sentinel_gain:.4f}")

        if "cefr_mae" in baseline and "cefr_mae" in candidate:
            if candidate["cefr_mae"] - baseline["cefr_mae"] > self.max_cefr_mae_regression:
                reasons.append(
                    f"CEFR MAE regressed {baseline['cefr_mae']:.4f} -> {candidate['cefr_mae']:.4f}"
                )

        if "finance_top1" in baseline and "finance_top1" in candidate:
            if baseline["finance_top1"] - candidate["finance_top1"] > self.max_finance_top1_drop:
                reasons.append(
                    f"Finance top-1 dropped {baseline['finance_top1']:.4f} -> {candidate['finance_top1']:.4f}"
                )

        if "ece" in baseline and "ece" in candidate:
            if candidate["ece"] - baseline["ece"] > self.max_ece_regression:
                reasons.append(f"ECE regressed {baseline['ece']:.4f} -> {candidate['ece']:.4f}")

        if "throughput_sps" in baseline and "throughput_sps" in candidate and baseline["throughput_sps"] > 0:
            drop_frac = (baseline["throughput_sps"] - candidate["throughput_sps"]) / baseline["throughput_sps"]
            if drop_frac > self.max_throughput_drop_frac:
                reasons.append(f"Throughput dropped {drop_frac * 100:.1f}%")

        if candidate.get("choice_flip_rate", 0.0) > 1e-6:
            reasons.append(f"Non-zero choice_flip_rate={candidate['choice_flip_rate']:.4f}")

        promote = len(reasons) == 0
        next_count = promoted_since_last_audit + (1 if promote else 0)
        need_audit = next_count >= self.audit_every_n_promotions
        return PromotionDecision(
            promote=promote,
            reasons=reasons if reasons else [f"PASS: S_sentinel {delta_s:+.4f}"],
            require_human_heldout_audit=need_audit,
        )


class FlywheelOrchestrator:
    """Coordinates hypothesis registration, boundary checks, and multi-metric promotion decisions."""

    def __init__(
        self,
        boundary: ReadOnlyEvalBoundary,
        ledger: HypothesisLedger,
        gate: MultiMetricPromotionGate | None = None,
    ):
        self.boundary = boundary
        self.ledger = ledger
        self.gate = gate or MultiMetricPromotionGate()

    def register_and_validate(
        self,
        hypothesis: HypothesisRecord,
        *,
        files_to_modify: Sequence[str | Path],
        datasets_used: Sequence[str],
    ) -> tuple[bool, str]:
        if self.ledger.is_duplicate_dead(hypothesis):
            return False, f"Duplicate dead hypothesis '{hypothesis.fingerprint}' rejected by ledger."

        ok_ds, msg_ds = self.boundary.check_walled_not_accessed(datasets_used)
        if not ok_ds:
            return False, msg_ds

        for f in files_to_modify:
            ok_f, msg_f = self.boundary.check_path_allowed_for_mutation(f)
            if not ok_f:
                return False, msg_f

        if self.ledger.promoted_count_since_last_audit() >= self.gate.audit_every_n_promotions:
            return False, "Paused: mandatory human mix_heldout audit required before further promotions."

        self.ledger.append(hypothesis)
        return True, "registered"

    def finalize_run(
        self,
        hypothesis: HypothesisRecord,
        baseline_metrics: dict[str, float],
        candidate_metrics: dict[str, float],
    ) -> PromotionDecision:
        decision = self.gate.evaluate(
            baseline_metrics,
            candidate_metrics,
            promoted_since_last_audit=self.ledger.promoted_count_since_last_audit(),
        )
        outcome = HypothesisRecord(
            hypothesis_id=hypothesis.hypothesis_id,
            target_slice=hypothesis.target_slice,
            expected_delta=hypothesis.expected_delta,
            patch_scope=hypothesis.patch_scope,
            rollback_rule=hypothesis.rollback_rule,
            status="promoted" if decision.promote else "rejected",
            metrics=candidate_metrics,
            fingerprint=hypothesis.fingerprint,
        )
        self.ledger.append(outcome)
        return decision
