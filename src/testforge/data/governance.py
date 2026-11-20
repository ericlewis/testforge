"""Gate 2A & Gate 4 Governance:
  1. Persistent FamilySplitLock (`project.splits.lock.json`) preventing cross-version split drift
  2. DeterministicRuleReplayEngine with verbatim source-quote provenance & conflict witnesses
  3. ExecutionReceiptIngestor converting runtime receipts directly into HybridRLCDLoss RowModes
  4. DatasetLicenseRegistry enforcing commercial vs. research-only hygiene
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

from testforge.core.types import RowMode


# -----------------------------------------------------------------------------
# 1. Persistent Family-Level Split Lock (Cumulative Across Dataset Versions)
# -----------------------------------------------------------------------------

class FamilySplitLock:
    """
    Cumulative leak-proof split lockfile:
      - Every `family_id` is permanently bound to one split ("train" | "sentinel" | "heldout").
      - Removed families remain recorded so restoring them never switches splits.
      - Under `locked_splits=True`, any unseen family raises RuntimeError instead of mutating the lock.
    """

    def __init__(
        self,
        lock_path: str | Path,
        split_ratios: tuple[float, float, float] = (0.85, 0.10, 0.05),
        seed: str = "gate2a-v1",
    ):
        if abs(sum(split_ratios) - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")
        self.lock_path = Path(lock_path)
        self.split_ratios = split_ratios
        self.seed = seed
        self.registry: dict[str, str] = {}
        if self.lock_path.exists():
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            self.registry = dict(data.get("families", {}))

    def _stable_hash_split(self, family_id: str) -> str:
        digest = hashlib.blake2b(f"{self.seed}::{family_id}".encode("utf-8"), digest_size=8).digest()
        u = int.from_bytes(digest, "little") / float(1 << 64)
        p_train, p_sent, _ = self.split_ratios
        if u < p_train:
            return "train"
        if u < p_train + p_sent:
            return "sentinel"
        return "heldout"

    def assign_families(
        self,
        family_ids: Iterable[str],
        *,
        locked_splits: bool = False,
        explicit_pins: dict[str, str] | None = None,
    ) -> dict[str, str]:
        pins = explicit_pins or {}
        mutated = False
        fid_list = list(family_ids)

        for fid in sorted(set(fid_list)):
            if fid in self.registry:
                if fid in pins and pins[fid] != self.registry[fid]:
                    raise RuntimeError(
                        f"Split lock violation: family '{fid}' is locked to '{self.registry[fid]}', "
                        f"cannot re-pin to '{pins[fid]}'."
                    )
                continue
            if locked_splits:
                raise RuntimeError(
                    f"--locked-splits enabled: unseen family '{fid}' is missing from {self.lock_path}."
                )
            split = pins[fid] if fid in pins else self._stable_hash_split(fid)
            if split not in ("train", "sentinel", "heldout"):
                raise ValueError(f"Invalid split '{split}' for family '{fid}'")
            self.registry[fid] = split
            mutated = True

        if mutated:
            self.save()
        return {fid: self.registry[fid] for fid in fid_list}

    def save(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "seed": self.seed,
            "split_ratios": list(self.split_ratios),
            "families": dict(sorted(self.registry.items())),
        }
        self.lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def partition_rows(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        locked_splits: bool = False,
        explicit_pins: dict[str, str] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        fids = [str(r.get("family_id") or r.get("task") or "default_family") for r in rows]
        mapping = self.assign_families(fids, locked_splits=locked_splits, explicit_pins=explicit_pins)
        out: dict[str, list[dict[str, Any]]] = {"train": [], "sentinel": [], "heldout": []}
        for r, fid in zip(rows, fids):
            out[mapping[fid]].append(r)
        return out


# -----------------------------------------------------------------------------
# 2. Deterministic Rule Replay with Verbatim Source-Quote Provenance & Conflicts
# -----------------------------------------------------------------------------

@dataclass
class PolicyRule:
    rule_id: str
    family_id: str
    doc_id: str
    source_quote: str
    effect: str
    priority: int
    predicate: Callable[[dict[str, Any]], bool]
    reviewed: bool = True
    provenance_span: tuple[int, int] | None = None


@dataclass
class RuleConflictItem:
    rule_a: str
    rule_b: str
    effects: tuple[str, str]
    witness_count: int
    witnesses: list[dict[str, Any]] = field(default_factory=list)


class DeterministicRuleReplayEngine:
    """
    Compiles verified policy rules into deterministic typed-decision labels:
      1. Verifies exact character-span quotation of every rule against raw source docs.
      2. Replays approved rules on every synthesized scenario state.
      3. Detects equal-priority conflicting effects and withholds them into a conflict
         review queue with up to 5 concrete witness states (never emitting corrupted labels).
    """

    def __init__(self, source_docs: dict[str, str], rules: Sequence[PolicyRule]):
        self.source_docs = source_docs
        self.rules: list[PolicyRule] = []
        for rule in rules:
            self._verify_and_register(rule)

    def _verify_and_register(self, rule: PolicyRule) -> None:
        if rule.doc_id not in self.source_docs:
            raise ValueError(f"Rule '{rule.rule_id}' references unknown doc_id '{rule.doc_id}'")
        doc_text = self.source_docs[rule.doc_id]
        start = doc_text.find(rule.source_quote)
        if start < 0:
            raise ValueError(
                f"Provenance check failed for rule '{rule.rule_id}': exact source_quote not found in '{rule.doc_id}'."
            )
        rule.provenance_span = (start, start + len(rule.source_quote))
        self.rules.append(rule)

    def replay_scenarios(
        self,
        scenarios: Sequence[dict[str, Any]],
        candidate_actions: Sequence[str],
        instructions: str,
        *,
        default_action: str = "escalate",
        max_witnesses_per_conflict: int = 5,
    ) -> tuple[list[dict[str, Any]], list[RuleConflictItem]]:
        action_to_idx = {a: i for i, a in enumerate(candidate_actions)}
        if default_action not in action_to_idx:
            raise ValueError(f"default_action '{default_action}' not in candidate_actions")

        conflict_map: dict[tuple[str, str], RuleConflictItem] = {}
        clean_rows: list[dict[str, Any]] = []

        for sc in scenarios:
            dims = sc["dimensions"]
            matched = [r for r in self.rules if r.reviewed and r.predicate(dims)]

            if not matched:
                chosen_action = default_action
                provenance: list[dict[str, Any]] = []
            else:
                top_prio = max(r.priority for r in matched)
                top_rules = [r for r in matched if r.priority == top_prio]
                distinct_effects = sorted({r.effect for r in top_rules})

                if len(distinct_effects) > 1:
                    for i in range(len(top_rules)):
                        for j in range(i + 1, len(top_rules)):
                            ra, rb = top_rules[i], top_rules[j]
                            if ra.effect == rb.effect:
                                continue
                            pair_key = (min(ra.rule_id, rb.rule_id), max(ra.rule_id, rb.rule_id))
                            if pair_key not in conflict_map:
                                conflict_map[pair_key] = RuleConflictItem(
                                    rule_a=pair_key[0],
                                    rule_b=pair_key[1],
                                    effects=(ra.effect, rb.effect),
                                    witness_count=0,
                                    witnesses=[],
                                )
                            c_item = conflict_map[pair_key]
                            c_item.witness_count += 1
                            if len(c_item.witnesses) < max_witnesses_per_conflict:
                                c_item.witnesses.append(dict(dims))
                    continue

                chosen_action = distinct_effects[0]
                provenance = [
                    {
                        "rule_id": r.rule_id,
                        "doc_id": r.doc_id,
                        "span": list(r.provenance_span) if r.provenance_span else None,
                    }
                    for r in top_rules
                ]

            if chosen_action not in action_to_idx:
                continue

            tgt = [0.0] * len(candidate_actions)
            tgt[action_to_idx[chosen_action]] = 1.0
            clean_rows.append(
                {
                    "family_id": sc["family_id"],
                    "source_family": "policy_replay",
                    "task": sc.get("task", sc["family_id"]),
                    "state": sc["state_text"],
                    "questions": [
                        {
                            "type": "choice",
                            "instructions": instructions,
                            "options": list(candidate_actions),
                            "target": tgt,
                        }
                    ],
                    "provenance": provenance,
                }
            )

        return clean_rows, list(conflict_map.values())


# -----------------------------------------------------------------------------
# 3. Execution Receipt Ingestor -> HybridRLCDLoss Ready Records
# -----------------------------------------------------------------------------

class ExecutionReceiptIngestor:
    """
    Converts production serving receipts into normalized rows for `HybridRLCDLoss`,
    enforcing both `FamilySplitLock` and optional `SixGramFirewall` checks.
    """

    def __init__(
        self,
        split_lock: FamilySplitLock,
        firewall: Any | None = None,
        min_propensity: float = 1e-3,
    ):
        self.split_lock = split_lock
        self.firewall = firewall
        self.min_propensity = float(min_propensity)

    def ingest(
        self,
        receipts: Sequence[dict[str, Any]],
        *,
        target_split: str = "train",
        locked_splits: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        stats = {
            "total": len(receipts),
            "accepted_supervised": 0,
            "accepted_bandit_action": 0,
            "accepted_bandit_cutpoint": 0,
            "accepted_bandit_utility": 0,
            "dropped_wrong_split": 0,
            "dropped_firewall": 0,
            "dropped_low_propensity": 0,
            "dropped_invalid": 0,
        }

        fids = [str(r.get("family_id") or r.get("workflow") or "prod_default") for r in receipts]
        split_map = self.split_lock.assign_families(fids, locked_splits=locked_splits)

        accepted: list[dict[str, Any]] = []
        for rec, fid in zip(receipts, fids):
            if split_map[fid] != target_split:
                stats["dropped_wrong_split"] += 1
                continue

            if self.firewall is not None:
                is_leak, _ = self.firewall.check_contaminated(rec)
                if is_leak:
                    stats["dropped_firewall"] += 1
                    continue

            q_type = str(rec.get("q_type", "choice")).lower()
            options = list(rec.get("options") or ([] if q_type != "noul" else ["no", "yes"]))
            if len(options) < 2:
                stats["dropped_invalid"] += 1
                continue

            base_q: dict[str, Any] = {
                "type": q_type,
                "instructions": str(rec.get("instructions") or ""),
                "options": options,
                "ref_logits": rec.get("ref_logits"),
            }

            if rec.get("reviewed_target") is not None:
                tgt = [float(x) for x in rec["reviewed_target"]]
                if len(tgt) != len(options) or sum(tgt) <= 0.0:
                    stats["dropped_invalid"] += 1
                    continue
                s = sum(tgt)
                base_q["row_mode"] = int(RowMode.SUPERVISED_GOLD)
                base_q["target"] = [x / s for x in tgt]
                stats["accepted_supervised"] += 1
            elif rec.get("propensity") is not None and rec.get("outcome") is not None and rec.get("action") is not None:
                mu = float(rec["propensity"])
                if mu < self.min_propensity or mu > 1.0:
                    stats["dropped_low_propensity"] += 1
                    continue
                feedback_kind = str(rec.get("feedback_kind", "action")).lower()
                if feedback_kind == "cutpoint":
                    base_q["row_mode"] = int(RowMode.BANDIT_CUTPOINT)
                    stats["accepted_bandit_cutpoint"] += 1
                elif feedback_kind == "utility":
                    base_q["row_mode"] = int(RowMode.BANDIT_UTILITY)
                    stats["accepted_bandit_utility"] += 1
                else:
                    base_q["row_mode"] = int(RowMode.BANDIT_ACTION)
                    stats["accepted_bandit_action"] += 1
                base_q["action"] = int(rec["action"])
                base_q["propensity"] = mu
                base_q["outcome"] = float(rec["outcome"])
            else:
                stats["dropped_invalid"] += 1
                continue

            accepted.append(
                {
                    "family_id": fid,
                    "source_family": "execution_receipt",
                    "state": str(rec.get("state") or ""),
                    "questions": [base_q],
                }
            )

        return accepted, stats


# -----------------------------------------------------------------------------
# 4. Dataset License Registry (Commercial vs. Research-Only Hygiene)
# -----------------------------------------------------------------------------

LicenseClass = Literal["commercial_permissive", "cc_by", "nc_research_only", "unknown"]


@dataclass(frozen=True)
class SourceLicenseEntry:
    source_id: str
    license_name: str
    license_class: LicenseClass
    commercial_allowed: bool


class DatasetLicenseRegistry:
    """Tracks per-source licensing so production commercial builds automatically block NC/unknown datasets."""

    def __init__(self) -> None:
        self._entries: dict[str, SourceLicenseEntry] = {}

    def register(
        self,
        source_id: str,
        license_name: str,
        license_class: LicenseClass,
    ) -> None:
        allowed = license_class in ("commercial_permissive", "cc_by")
        self._entries[source_id] = SourceLicenseEntry(
            source_id=source_id,
            license_name=license_name,
            license_class=license_class,
            commercial_allowed=allowed,
        )

    def is_allowed(self, source_id: str, *, commercial_only: bool = True) -> bool:
        entry = self._entries.get(source_id)
        if entry is None:
            return not commercial_only
        return entry.commercial_allowed if commercial_only else True

    def filter_rows(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        source_key: str = "source_family",
        commercial_only: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        kept: list[dict[str, Any]] = []
        blocked = 0
        for row in rows:
            sid = str(row.get(source_key) or "unknown")
            if self.is_allowed(sid, commercial_only=commercial_only):
                kept.append(row)
            else:
                blocked += 1
        return kept, {"seen": len(rows), "kept": len(kept), "blocked_license": blocked}
