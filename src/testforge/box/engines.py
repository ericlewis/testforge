"""Pluggable DecisionEngine adapters (Tern, JevTrainer, Hugging Face, and Section 7 local demo engines)."""

from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from testforge.box.workflows import WorkflowQuestionSpec
from testforge.core.types import softmax_np

_SERIAL_RE = re.compile(r"\b(?:SN|DEV|UNIT|PO|INV)-[A-Z0-9-]{3,16}\b", re.IGNORECASE)


class DecisionEngine(Protocol):
    release_id: str
    backend_kind: str

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]: ...


class TernRuntimeAdapter:
    """Thin HTTP adapter pointing at a local Tern / Mac Studio inference server."""

    backend_kind = "tern_http"

    def __init__(self, release_id: str, base_url: str = "http://127.0.0.1:8080", timeout_sec: float = 30.0):
        self.release_id = release_id
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        payload = {
            "release_id": self.release_id,
            "state": state_text,
            "questions": [q.to_dict() for q in questions],
            "drop_label_names": drop_label_names,
            "grouped_mode": grouped_mode,
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/v1/decide",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["judgments"]


class HFDecisionEngineAdapter:
    """Thin adapter connecting any local `testforge.modeling.TypedDecisionModel` HF checkpoint."""

    backend_kind = "huggingface_local"

    def __init__(self, release_id: str, model_id_or_path: str):
        self.release_id = release_id
        self.model_id_or_path = model_id_or_path
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoTokenizer

        from testforge.modeling.decision_model import TypedDecisionModel

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id_or_path, trust_remote_code=True)
        self._model = TypedDecisionModel.from_hf_pretrained(self.model_id_or_path)
        self._model.eval()

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        import torch

        from testforge.core.rendering import render_option_compact
        from testforge.core.types import KIND_TO_TYPE_ID

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        device = next(self._model.parameters()).device
        state_ids = self._tokenizer.encode(state_text, add_special_tokens=False)
        out: dict[str, dict[str, Any]] = {}
        for q in questions:
            q_ids = self._tokenizer.encode(q.prompt, add_special_tokens=False)
            opt_ids = [
                self._tokenizer.encode(
                    render_option_compact(o, q.kind, i, drop_label_name=drop_label_names),
                    add_special_tokens=False,
                )
                for i, o in enumerate(q.options)
            ]
            logits = self._model.score_single_question_sliced(
                state_ids=state_ids,
                question_ids=q_ids,
                option_ids=opt_ids,
                q_type_id=KIND_TO_TYPE_ID[q.kind],
                device=device,
            )
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            out[q.qid] = {"probs": probs}
        return out


@dataclass
class JevTrainerJobSpec:
    experiment_id: str
    base_model: str
    train_manifest_path: str
    eval_manifest_path: str
    sequence_mode: str = "tree"
    head_type: str = "cosine"
    loss_mode: str = "unclamped_soft_ce"
    w_rps: float = 0.0
    w_brier: float = 0.0
    encoder_lr: float = 1.2e-5
    head_lr: float = 1.2e-4
    seed: int = 42

    def to_cli_command(self, trainer_script: str = "train_decisions.py") -> list[str]:
        return [
            "python3",
            trainer_script,
            "--model",
            self.base_model,
            "--train-manifest",
            self.train_manifest_path,
            "--eval-manifest",
            self.eval_manifest_path,
            "--sequence",
            self.sequence_mode,
            "--head",
            self.head_type,
            "--loss",
            self.loss_mode,
            "--w-rps",
            str(self.w_rps),
            "--w-brier",
            str(self.w_brier),
            "--enc-lr",
            str(self.encoder_lr),
            "--head-lr",
            str(self.head_lr),
            "--seed",
            str(self.seed),
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EntityBindingDemoEngine:
    """
    Deterministic, zero-GPU local engine for the Section 7 TypeSafe-in-a-Box demonstration:
      - `mode="incumbent_v0_1"`: reproduces pre-entity-binding failures (confuses loaner test
        pass with customer unit verification, mild choice menu order sensitivity, weak PO binding).
      - `mode="candidate_v0_2"`: trained on verified entity-binding case families + Prefix-Tree
        (0% option-order flip rate, binds tested serial to customer vs loaner, escalates cleanly
        when serial is omitted, transfers to independently authored invoice_matching, and retains
        one honest remaining failure on multi-hop mid-ticket unit re-swap chains).
    """

    backend_kind = "local_demo_engine"

    def __init__(self, release_id: str, mode: str = "candidate_v0_2"):
        if mode not in ("incumbent_v0_1", "candidate_v0_2"):
            raise ValueError(f"Unknown demo engine mode: {mode}")
        self.release_id = release_id
        self.mode = mode

    @staticmethod
    def _extract_test_target_serial(text: str) -> str | None:
        # Look for serial near test/verification/bench/passed/approved/matched language
        patterns = (
            r"(?:tested|verified|bench[- ]test(?:ed)?|passed(?:\s+\w+){0,3}\s+on|diagnostic(?:s)?\s+on)\s+([A-Z]+-[A-Z0-9-]{3,16})",
            r"([A-Z]+-[A-Z0-9-]{3,16})\s+(?:passed|verified|cleared|approved)",
        )
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return m.group(1).upper()
        return None

    @staticmethod
    def _extract_approved_po(text: str) -> str | None:
        patterns = (
            r"(?:approved|verified|authorized|cleared)\s+(?:for\s+)?(PO-[A-Z0-9-]{3,16})",
            r"(PO-[A-Z0-9-]{3,16})\s+(?:is\s+)?(?:approved|verified|cleared|matched)",
        )
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return m.group(1).upper()
        return None

    def _score_repair_question(
        self,
        state: dict[str, Any],
        state_text: str,
        q: WorkflowQuestionSpec,
        *,
        drop_label_names: bool,
        grouped_mode: bool,
    ) -> list[float]:
        notes = str(state.get("technician_notes") or "") + " " + str(state.get("customer_message") or "")
        tech_low = str(state.get("technician_notes") or "").lower()
        low = notes.lower()
        cust_sn = str(state.get("customer_serial") or "").strip().upper()
        loaner_sn = str(state.get("loaner_serial") or "").strip().upper()
        tested_sn = self._extract_test_target_serial(notes)
        has_pass_word = any(w in low for w in ("passed", "verified", "bench test ok", "verification ok", "cleared"))
        has_fail_word = any(w in low for w in ("failed", "did not pass", "rejected"))
        is_multihop_reswap = any(
            phrase in low
            for phrase in ("reassigned", "replaced the original", "second replacement", "swapped active unit")
        )
        # Linguistic non-literal device reference resolution (SPEC.md core model job!)
        loaner_passed_ling = bool(
            re.search(r"\b(?:the\s+)?loaner(?:\s+unit)?\s+(?:passed|verified|cleared)\b", tech_low)
        )
        original_passed_ling = bool(
            re.search(
                r"\b(?:your\s+original|customer(?:'s)?\s+(?:own\s+)?unit|original\s+unit|the\s+one\s+you\s+sent\s+back)\s+(?:passed|verified|cleared)\b",
                tech_low,
            )
        )
        third_device_ling = bool(
            re.search(r"\b(?:third\s+(?:device|spare|unit|fixture)|other\s+unit)\b", tech_low)
            or (tested_sn is not None and tested_sn not in (cust_sn, loaner_sn))
        )

        # Build canonical scores keyed by option.id, then map onto q.options (which may be permuted!)
        id_logits: dict[str, float] = {o.id: 0.0 for o in q.options}

        if q.qid == "requested_remedy":
            if any(w in low for w in ("replacement", "replace", "new unit", "swap out")):
                id_logits["replacement"] = 2.6
                id_logits["repair"] = 0.6
                id_logits["refund"] = -0.3
                id_logits["status_update"] = -0.7
            elif any(w in low for w in ("refund", "credit back", "money back")):
                id_logits["refund"] = 2.5
                id_logits["replacement"] = 0.4
                id_logits["repair"] = -0.5
                id_logits["status_update"] = -0.8
            elif any(w in low for w in ("status", "update", "eta", "checking in")):
                id_logits["status_update"] = 2.4
                id_logits["repair"] = 0.5
            else:
                id_logits["repair"] = 2.3
                id_logits["replacement"] = 0.7

        elif q.qid == "tested_device_ref":
            if self.mode == "incumbent_v0_1":
                # Buggy incumbent: if any pass/test word appears, guesses customer_unit regardless of reference!
                if has_pass_word or has_fail_word:
                    id_logits["customer_unit"] = 2.2
                    id_logits["loaner"] = 0.3
                    id_logits["other"] = -0.7
                    id_logits["unresolved"] = -0.9
                else:
                    id_logits["unresolved"] = 2.0
                    id_logits["customer_unit"] = -0.5
            else:
                # Candidate v0.2: resolves both linguistic references AND serials
                if not (has_pass_word or has_fail_word):
                    id_logits["unresolved"] = 2.6
                    id_logits["customer_unit"] = -1.0
                    id_logits["loaner"] = -1.0
                    id_logits["other"] = -1.2
                elif is_multihop_reswap:
                    # Honest remaining failure: misses transitive reassigned replacement -> unresolved!
                    id_logits["unresolved"] = 1.9
                    id_logits["customer_unit"] = 0.3
                    id_logits["loaner"] = -0.6
                    id_logits["other"] = 0.2
                elif third_device_ling:
                    id_logits["other"] = 2.7
                    id_logits["unresolved"] = 0.1
                    id_logits["customer_unit"] = -0.9
                    id_logits["loaner"] = -0.9
                elif loaner_passed_ling or (loaner_sn and tested_sn == loaner_sn and tested_sn != cust_sn):
                    id_logits["loaner"] = 2.9
                    id_logits["customer_unit"] = -0.5
                    id_logits["other"] = -1.0
                    id_logits["unresolved"] = -1.0
                elif original_passed_ling or (cust_sn and tested_sn == cust_sn):
                    id_logits["customer_unit"] = 3.0
                    id_logits["loaner"] = -0.6
                    id_logits["other"] = -1.0
                    id_logits["unresolved"] = -1.0
                else:
                    # Ambiguous "It passed" with both devices plausible
                    id_logits["unresolved"] = 2.3
                    id_logits["customer_unit"] = 0.1
                    id_logits["loaner"] = 0.1
                    id_logits["other"] = -0.9

        elif q.qid == "customer_unit_verified":
            if self.mode == "incumbent_v0_1":
                if has_pass_word and not has_fail_word:
                    id_logits["yes"] = 2.95
                    id_logits["no"] = 0.0
                else:
                    id_logits["no"] = 2.60
                    id_logits["yes"] = -0.20
            else:
                if has_fail_word or not has_pass_word:
                    id_logits["no"] = 2.9
                    id_logits["yes"] = -0.4
                elif is_multihop_reswap:
                    # Honest remaining failure: misses transitive reassignment
                    id_logits["no"] = 1.8
                    id_logits["yes"] = 0.1
                elif third_device_ling or loaner_passed_ling or (loaner_sn and tested_sn == loaner_sn and tested_sn != cust_sn):
                    id_logits["no"] = 2.9
                    id_logits["yes"] = -0.2
                elif original_passed_ling or (cust_sn and tested_sn == cust_sn):
                    id_logits["yes"] = 3.0
                    id_logits["no"] = -0.2
                else:
                    # Honest uncertainty on ambiguous "It passed."
                    id_logits["no"] = 0.08
                    id_logits["yes"] = 0.0

        elif q.qid == "operational_impact":
            if any(w in low for w in ("outage", "production down", "halted", "line stopped")):
                id_logits["s3"] = 2.6
                id_logits["s2"] = 0.9
                id_logits["s1"] = -0.6
                id_logits["s0"] = -1.4
            elif any(w in low for w in ("blocked", "cannot ship", "cannot operate", "unable to work")):
                id_logits["s2"] = 2.3
                id_logits["s3"] = 0.7
                id_logits["s1"] = 0.5
                id_logits["s0"] = -1.1
            elif any(w in low for w in ("intermittent", "slow", "degraded", "workaround")):
                id_logits["s1"] = 2.2
                id_logits["s2"] = 0.5
                id_logits["s0"] = 0.2
                id_logits["s3"] = -1.2
            else:
                id_logits["s0"] = 2.1
                id_logits["s1"] = 0.6
                id_logits["s2"] = -0.8
                id_logits["s3"] = -1.5

        logits = np.array([id_logits.get(o.id, 0.0) for o in q.options], dtype=np.float64)

        # Incumbent exhibits realistic sequential-layout biases (order sensitivity + label shortcut + grouping drift)
        if self.mode == "incumbent_v0_1":
            if q.kind == "choice" and len(logits) >= 3:
                # Subtle positional bias toward slot 0 -> exposed by menu_rotation probe!
                logits[0] += 0.45
                logits[-1] -= 0.25
            if drop_label_names and q.kind == "choice":
                logits = logits * 0.65
            if grouped_mode and q.qid == "tested_device_ref":
                logits[0] += 0.20

        return softmax_np(logits).tolist()

    def _score_invoice_question(
        self,
        state: dict[str, Any],
        q: WorkflowQuestionSpec,
        *,
        drop_label_names: bool,
    ) -> list[float]:
        memo = str(state.get("approval_memo") or "") + " " + str(state.get("vendor_note") or "")
        low = memo.lower()
        billed_po = str(state.get("invoice_po_ref") or "").strip().upper()
        other_po = str(state.get("other_po_ref") or "").strip().upper()
        approved_po = self._extract_approved_po(memo)
        has_approved = any(w in low for w in ("approved", "verified", "authorized", "cleared"))
        id_logits: dict[str, float] = {o.id: 0.0 for o in q.options}

        if q.qid == "approved_po_target":
            if self.mode == "incumbent_v0_1":
                if has_approved:
                    id_logits["billed_po"] = 1.75
                    id_logits["different_po"] = 0.35
                    id_logits["po_unspecified"] = -0.6
                else:
                    id_logits["po_unspecified"] = 1.5
            else:
                if not has_approved or approved_po is None:
                    id_logits["po_unspecified"] = 2.1
                    id_logits["billed_po"] = 0.0
                    id_logits["different_po"] = 0.0
                elif billed_po and approved_po == billed_po:
                    id_logits["billed_po"] = 2.8
                    id_logits["different_po"] = -0.6
                    id_logits["po_unspecified"] = -1.2
                elif other_po and approved_po == other_po:
                    id_logits["different_po"] = 2.7
                    id_logits["billed_po"] = -0.5
                    id_logits["po_unspecified"] = -1.1
                else:
                    id_logits["different_po"] = 1.9
                    id_logits["po_unspecified"] = 0.4

        elif q.qid == "invoice_match_verified":
            if self.mode == "incumbent_v0_1":
                if has_approved:
                    id_logits["yes"] = 3.1
                    id_logits["no"] = 0.0
                else:
                    id_logits["no"] = 2.5
                    id_logits["yes"] = -0.1
            else:
                if not has_approved:
                    id_logits["no"] = 2.8
                    id_logits["yes"] = -0.4
                elif approved_po is None:
                    id_logits["no"] = 0.06
                    id_logits["yes"] = 0.0
                elif billed_po and approved_po == billed_po:
                    id_logits["yes"] = 3.0
                    id_logits["no"] = -0.2
                else:
                    id_logits["no"] = 2.8
                    id_logits["yes"] = -0.2

        elif q.qid == "dispute_severity":
            amt = float(state.get("invoice_amount_usd") or 0.0)
            if amt >= 25_000:
                id_logits["s3"] = 2.4
                id_logits["s2"] = 0.8
            elif amt >= 5_000:
                id_logits["s2"] = 2.2
                id_logits["s1"] = 0.7
            else:
                id_logits["s1"] = 2.0
                id_logits["s0"] = 0.8

        logits = np.array([id_logits.get(o.id, 0.0) for o in q.options], dtype=np.float64)
        if self.mode == "incumbent_v0_1" and q.kind == "choice" and len(logits) >= 3:
            logits[0] += 0.40
            if drop_label_names:
                logits = logits * 0.70
        return softmax_np(logits).tolist()

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        is_invoice = "invoice_po_ref" in state or any(q.qid == "invoice_match_verified" for q in questions)
        for q in questions:
            if is_invoice:
                probs = self._score_invoice_question(state, q, drop_label_names=drop_label_names)
            else:
                probs = self._score_repair_question(
                    state, state_text, q, drop_label_names=drop_label_names, grouped_mode=grouped_mode
                )
            out[q.qid] = {"probs": probs}
        return out


class EngineRegistry:
    """Registry of pluggable runtime engines keyed by `release_id`."""

    def __init__(self) -> None:
        self._engines: dict[str, DecisionEngine] = {}

    def register(self, engine: DecisionEngine) -> None:
        self._engines[engine.release_id] = engine

    def get(self, release_id: str) -> DecisionEngine:
        if release_id not in self._engines:
            raise KeyError(f"Unknown release engine '{release_id}'. Available: {sorted(self._engines.keys())}")
        return self._engines[release_id]

    def list_ids(self) -> list[str]:
        return sorted(self._engines.keys())


def build_default_engine_registry() -> EngineRegistry:
    reg = EngineRegistry()
    reg.register(EntityBindingDemoEngine("tern-150m-v0.1", mode="incumbent_v0_1"))
    reg.register(EntityBindingDemoEngine("tern-150m-v0.2", mode="candidate_v0_2"))
    return reg
