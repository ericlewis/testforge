"""Versioned Workflow Directory Contract: declarative `workflow.json` + pure deterministic `policy.py`."""

from __future__ import annotations

import importlib.util
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from testforge.box.identities import (
    VALID_TARGET_SEMANTICS,
    ReadoutReceipt,
    TargetSemantics,
    VisibilityReport,
    compute_question_schema_id,
    compute_visibility_report,
    compute_visible_state_id,
)
from testforge.core.rendering import render_option_compact
from testforge.core.types import OptionSpec, PrimitiveKind


@dataclass
class WorkflowQuestionSpec:
    qid: str
    kind: PrimitiveKind
    prompt: str
    target_semantics: TargetSemantics
    options: list[OptionSpec]
    negated_prompt: str | None = None
    description: str = ""

    @property
    def question_schema_id(self) -> str:
        return compute_question_schema_id(
            self.kind, self.prompt, [o.label for o in self.options], self.target_semantics
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "kind": self.kind,
            "prompt": self.prompt,
            "target_semantics": self.target_semantics,
            "negated_prompt": self.negated_prompt,
            "description": self.description,
            "question_schema_id": self.question_schema_id,
            "options": [asdict(o) for o in self.options],
        }


@dataclass
class DecisionOutcome:
    action: str
    automated: bool
    insufficient_evidence: bool
    reason: str
    route_kind: str = "model_linguistic_judgment"  # "deterministic_literal_match" | "model_linguistic_judgment" | "escalation_guardrail"
    expected_costs: dict[str, float] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowPackage:
    workflow_id: str
    version: str
    title: str
    description: str
    domain: str
    questions: list[WorkflowQuestionSpec]
    thresholds: dict[str, float]
    cost_matrix: dict[str, list[float]]
    examples: list[dict[str, Any]]
    edit_assertions: list[dict[str, Any]]
    root_dir: Path
    policy_fn: Callable[[dict[str, Any], dict[str, dict[str, Any]], dict[str, float], VisibilityReport], DecisionOutcome]

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "version": self.version,
            "title": self.title,
            "description": self.description,
            "domain": self.domain,
            "questions": [q.to_dict() for q in self.questions],
            "thresholds": self.thresholds,
            "cost_matrix": self.cost_matrix,
            "examples": self.examples,
            "edit_assertions": self.edit_assertions,
        }


@dataclass
class WorkflowExecutionTrace:
    workflow_id: str
    workflow_version: str
    release_id: str
    visible_state_id: str
    state: dict[str, Any]
    judgments: dict[str, dict[str, Any]]
    outcome: DecisionOutcome
    visibility: VisibilityReport
    latency_ms: float
    readout_receipt: ReadoutReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "release_id": self.release_id,
            "visible_state_id": self.visible_state_id,
            "state": self.state,
            "judgments": self.judgments,
            "outcome": self.outcome.to_dict(),
            "visibility": self.visibility.to_dict(),
            "latency_ms": round(self.latency_ms, 3),
            "readout_receipt": self.readout_receipt.to_dict() if self.readout_receipt else None,
        }


def state_to_visible_text(state: Mapping[str, Any]) -> str:
    """Deterministic human- and model-readable rendering of structured workflow state."""
    parts = []
    for k, v in state.items():
        if isinstance(v, (dict, list)):
            parts.append(f"{k}: {json.dumps(v, sort_keys=True, ensure_ascii=False)}")
        else:
            parts.append(f"{k}: {v}")
    return "\n".join(parts)


def load_workflow_dir(workflow_dir: str | Path) -> WorkflowPackage:
    """Loads a versioned workflow directory (`workflow.json` + pure deterministic `policy.py`)."""
    root = Path(workflow_dir).resolve()
    manifest_path = root / "workflow.json"
    policy_path = root / "policy.py"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing workflow.json in {root}")
    if not policy_path.exists():
        raise FileNotFoundError(f"Missing policy.py in {root}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    questions: list[WorkflowQuestionSpec] = []
    for qd in raw["questions"]:
        sem = str(qd.get("target_semantics", ""))
        if sem not in VALID_TARGET_SEMANTICS:
            raise ValueError(
                f"Workflow '{raw['workflow_id']}' question '{qd['qid']}' has invalid target_semantics '{sem}'. "
                f"Must be one of {VALID_TARGET_SEMANTICS}."
            )
        opts = [
            OptionSpec(id=str(o["id"]), label=str(o["label"]), description=str(o.get("description", "")))
            for o in qd["options"]
        ]
        questions.append(
            WorkflowQuestionSpec(
                qid=str(qd["qid"]),
                kind=qd["kind"],
                prompt=str(qd["prompt"]),
                target_semantics=sem,  # type: ignore[arg-type]
                options=opts,
                negated_prompt=qd.get("negated_prompt"),
                description=str(qd.get("description", "")),
            )
        )

    spec = importlib.util.spec_from_file_location(f"testforge_wf_{raw['workflow_id']}", policy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load policy module at {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "decide"):
        raise AttributeError(f"policy.py in {root} must define `decide(state, judgments, thresholds, visibility)`")

    return WorkflowPackage(
        workflow_id=str(raw["workflow_id"]),
        version=str(raw["version"]),
        title=str(raw["title"]),
        description=str(raw.get("description", "")),
        domain=str(raw.get("domain", "general")),
        questions=questions,
        thresholds=dict(raw.get("thresholds", {})),
        cost_matrix=dict(raw.get("cost_matrix", {})),
        examples=list(raw.get("examples", [])),
        edit_assertions=list(raw.get("edit_assertions", [])),
        root_dir=root,
        policy_fn=mod.decide,
    )


def list_workflows(workflows_root: str | Path) -> list[WorkflowPackage]:
    root = Path(workflows_root)
    if not root.exists():
        return []
    pkgs = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "workflow.json").exists():
            pkgs.append(load_workflow_dir(child))
    return pkgs


def run_workflow(
    workflow: WorkflowPackage,
    engine: Any,
    state: dict[str, Any],
    *,
    max_seq_tokens: int = 4096,
    max_option_tokens: int = 512,
    option_permutations: Mapping[str, Sequence[int]] | None = None,
    drop_label_names: bool = False,
    grouped_mode: bool = True,
) -> WorkflowExecutionTrace:
    """
    Executes one fixed workflow against any pluggable DecisionEngine, computing:
      1. Exact Sev VisibilityReport (flagging any state/option truncation)
      2. Complete typed probability distributions per question (tagged with target_semantics)
      3. Deterministic application policy outcome via `workflow.policy_fn`
    """
    t0 = time.perf_counter()
    state_text = state_to_visible_text(state)
    perms = option_permutations or {}

    rendered_qs: list[dict[str, Any]] = []
    effective_questions: list[WorkflowQuestionSpec] = []
    inv_maps: dict[str, list[int]] = {}

    for q in workflow.questions:
        K = len(q.options)
        order = list(perms[q.qid]) if q.qid in perms else list(range(K))
        inv_maps[q.qid] = order
        shown_opts = [q.options[i] for i in order]
        effective_questions.append(
            WorkflowQuestionSpec(
                qid=q.qid,
                kind=q.kind,
                prompt=q.prompt,
                target_semantics=q.target_semantics,
                options=shown_opts,
                negated_prompt=q.negated_prompt,
                description=q.description,
            )
        )
        rendered_qs.append(
            {
                "qid": q.qid,
                "prompt": q.prompt,
                "options": [
                    {
                        "id": o.id,
                        "label": o.label,
                        "description": o.description,
                        "rendered": render_option_compact(
                            o, q.kind, idx, drop_label_name=drop_label_names
                        ),
                    }
                    for idx, o in enumerate(shown_opts)
                ],
            }
        )

    visibility = compute_visibility_report(
        state_text=state_text,
        rendered_questions=rendered_qs,
        max_seq_tokens=max_seq_tokens,
        max_option_tokens=max_option_tokens,
    )

    # Call engine (either grouped multi-question pass or isolated single-question passes)
    if grouped_mode:
        raw_preds = engine.predict_workflow(
            state=state,
            state_text=state_text,
            questions=effective_questions,
            drop_label_names=drop_label_names,
            grouped_mode=True,
        )
    else:
        raw_preds = {}
        for eq in effective_questions:
            single = engine.predict_workflow(
                state=state,
                state_text=state_text,
                questions=[eq],
                drop_label_names=drop_label_names,
                grouped_mode=False,
            )
            raw_preds[eq.qid] = single[eq.qid]

    # Invert any option permutation back to canonical option order for policy & comparison
    judgments: dict[str, dict[str, Any]] = {}
    presented_ids: dict[str, list[str]] = {}
    all_complete = True
    any_missing = False

    for q in workflow.questions:
        order = inv_maps[q.qid]
        presented_ids[q.qid] = [q.options[i].id for i in order]
        raw_entry = raw_preds[q.qid]
        shown_probs = list(raw_entry.get("probs") or [])
        score_avail = str(raw_entry.get("score_availability", "complete"))
        if score_avail != "complete" or len(shown_probs) != len(q.options):
            all_complete = False
        canon_probs = [0.0] * len(q.options)
        if len(shown_probs) == len(q.options):
            for shown_i, orig_i in enumerate(order):
                canon_probs[orig_i] = float(shown_probs[shown_i])
        tot = sum(max(0.0, p) for p in canon_probs)
        if tot <= 1e-12:
            # SPEC: Never turn an all-zero vector into a fake uniform distribution!
            all_complete = False
            any_missing = True
            canon_probs = []
            top_i = -1
            top_id = "unsupported"
            top_label = "Unsupported / Missing Score"
            conf = 0.0
        else:
            canon_probs = [max(0.0, p) / tot for p in canon_probs]
            max_p = max(canon_probs)
            top_i = next(i for i, p in enumerate(canon_probs) if abs(p - max_p) <= 1e-12)
            top_id = q.options[top_i].id
            top_label = q.options[top_i].label
            conf = canon_probs[top_i]

        judgments[q.qid] = {
            "qid": q.qid,
            "kind": q.kind,
            "target_semantics": q.target_semantics,
            "question_schema_id": q.question_schema_id,
            "option_ids": [o.id for o in q.options],
            "option_labels": [o.label for o in q.options],
            "probs": [round(p, 6) for p in canon_probs],
            "score_complete": bool(score_avail == "complete" and len(canon_probs) == len(q.options)),
            "eligible_soft_target": bool(score_avail == "complete" and len(canon_probs) == len(q.options)),
            "top_index": top_i,
            "top_id": top_id,
            "top_label": top_label,
            "confidence": round(conf, 6),
        }

    if any_missing or not all_complete:
        outcome = DecisionOutcome(
            action="propose_review_unsupported",
            automated=False,
            insufficient_evidence=True,
            route_kind="escalation_guardrail",
            reason="Incomplete or all-zero model probabilities quarantined; routed to review.",
            checks={"score_complete": False},
        )
    else:
        outcome = workflow.policy_fn(state, judgments, workflow.thresholds, visibility)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    receipt = ReadoutReceipt(
        engine_revision=getattr(engine, "backend_kind", "unknown"),
        release_id=getattr(engine, "release_id", "unknown"),
        renderer_version="compact-v1",
        presented_semantic_option_ids=presented_ids,
        score_availability="missing_all" if any_missing else ("complete" if all_complete else "partial_top_logprobs"),
        eligible_soft_target=bool(all_complete and not any_missing and not visibility.any_truncated),
        readout_method="native_fixed_menu",
        prior_revision=None,
        num_reads=1 if grouped_mode else len(workflow.questions),
        fallback_used=False,
        elapsed_ms=round(latency_ms, 3),
        proposed_route=outcome.action,
        unsupported_reason=(
            "truncated_input"
            if visibility.any_truncated
            else ("incomplete_scores" if not all_complete else None)
        ),
    )

    return WorkflowExecutionTrace(
        workflow_id=workflow.workflow_id,
        workflow_version=workflow.version,
        release_id=getattr(engine, "release_id", "unknown"),
        visible_state_id=compute_visible_state_id(state),
        state=state,
        judgments=judgments,
        outcome=outcome,
        visibility=visibility,
        latency_ms=latency_ms,
        readout_receipt=receipt,
    )
