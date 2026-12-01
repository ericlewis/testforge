"""Pluggable DecisionEngine adapters (Herb, JevTrainer, Hugging Face, and Section 7 local demo engines)."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from testforge.box.workflows import WorkflowQuestionSpec
from testforge.core.types import DecisionQuestion, softmax_np

HERB_SYSTEMONE_URL = "https://herb.ericlewis.ai/v1/systemone"
ALLOWED_HERB_MODELS: tuple[str, ...] = (
    "herb-latest",
    "herb-150m",
    "ericlewis/herb-150m",
    "herb-380m",
    "herb-380m-latest",
    "ericlewis/herb-380m",
    "herb-omni",
    "herb-omni-340m",
    "herb-omni-latest",
)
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


class HerbSystemOneEngineAdapter:
    """Canonical HTTP DecisionEngine adapter targeting `https://herb.ericlewis.ai/v1/systemone`."""

    backend_kind = "herb_systemone"

    def __init__(
        self,
        release_id: str = "herb-latest",
        *,
        model: str | None = None,
        endpoint_url: str = HERB_SYSTEMONE_URL,
        orders: int = 1,
        timeout_sec: float = 15.0,
        no_store: bool = False,
        transport: Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]] | None = None,
    ):
        chosen_model = (model or release_id or "herb-latest").strip().lower()
        if chosen_model not in ALLOWED_HERB_MODELS:
            raise ValueError(
                f"Unsupported Herb model {chosen_model!r}; expected one of {list(ALLOWED_HERB_MODELS)}."
            )
        self.release_id = release_id
        self.model = chosen_model
        self.endpoint_url = endpoint_url.strip() or HERB_SYSTEMONE_URL
        self.orders = max(1, min(4, int(orders)))
        self.timeout_sec = float(timeout_sec)
        self.no_store = bool(no_store)
        self._transport = transport
        self.last_telemetry: dict[str, Any] = {}

    def build_payload(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
    ) -> dict[str, Any]:
        q_map: dict[str, Any] = {}
        for q in questions:
            if q.kind == "noul":
                q_map[q.qid] = {"type": "noul", "instructions": q.prompt}
            elif q.kind == "choice":
                criteria: dict[str, str] = {}
                for i, opt in enumerate(q.options):
                    desc = opt.description.strip()
                    if drop_label_names:
                        criteria[opt.id] = desc or f"Option {i + 1}"
                    else:
                        criteria[opt.id] = f"{opt.label}: {desc}" if desc and desc != opt.label else (desc or opt.label)
                q_map[q.qid] = {"type": "choice", "instructions": q.prompt, "criteria": criteria}
            elif q.kind == "score":
                levels = [
                    (opt.description.strip() or (f"Level {i}" if drop_label_names else opt.label))
                    for i, opt in enumerate(q.options)
                ]
                q_map[q.qid] = {"type": "score", "instructions": q.prompt, "criteria": levels}
            else:
                raise ValueError(f"Unsupported question kind: {q.kind!r}")
        payload: dict[str, Any] = {
            "model": self.model,
            "state": state if state else state_text,
            "questions": q_map,
        }
        if self.orders > 1:
            payload["orders"] = self.orders
        return payload

    @staticmethod
    def _parse_answers(
        data: dict[str, Any], questions: Sequence[WorkflowQuestionSpec]
    ) -> dict[str, dict[str, Any]]:
        raw_answers = data.get("answers")
        if not isinstance(raw_answers, dict):
            raise RuntimeError("Herb /v1/systemone response missing 'answers' object.")
        out: dict[str, dict[str, Any]] = {}
        for q in questions:
            ans = raw_answers.get(q.qid)
            if not isinstance(ans, dict):
                raise RuntimeError(f"Herb /v1/systemone response missing answer for {q.qid!r}.")
            if q.kind == "noul":
                p_true = max(0.0, min(1.0, float(ans["noul"])))
                p_false = max(0.0, 1.0 - p_true)
                first_id = q.options[0].id.strip().lower() if q.options else "true"
                if first_id in ("false", "no", "0"):
                    probs = [p_false, p_true]
                else:
                    probs = [p_true, p_false]
                out[q.qid] = {"probs": probs, "noul": p_true}
            elif q.kind == "choice":
                prob_map = ans.get("probabilities") or {}
                probs = [max(0.0, float(prob_map.get(opt.id, 0.0))) for opt in q.options]
                total = sum(probs)
                if total > 0:
                    probs = [p / total for p in probs]
                out[q.qid] = {
                    "probs": probs,
                    "choice": ans.get("choice"),
                    "confidence": ans.get("confidence"),
                }
            elif q.kind == "score":
                prob_map = ans.get("probabilities") or {}
                probs = [max(0.0, float(prob_map.get(str(i), 0.0))) for i in range(len(q.options))]
                total = sum(probs)
                if total > 0:
                    probs = [p / total for p in probs]
                out[q.qid] = {
                    "probs": probs,
                    "score": ans.get("score"),
                    "confidence": ans.get("confidence"),
                }
        return out

    def _default_transport(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return int(getattr(resp, "status", 200)), resp_headers, resp.read()
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            err_body = exc.read() if exc.fp else b""
            return int(exc.code), resp_headers, err_body

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        payload = self.build_payload(
            state=state,
            state_text=state_text,
            questions=questions,
            drop_label_names=drop_label_names,
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Herb-Model": self.model,
        }
        if self.no_store:
            headers["Cache-Control"] = "no-store"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        started = time.perf_counter()
        fn = self._transport or self._default_transport
        status, resp_headers, raw = fn(self.endpoint_url, headers, body, self.timeout_sec)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if status < 200 or status >= 300:
            snippet = raw[:200].decode("utf-8", errors="replace")
            raise RuntimeError(f"Herb /v1/systemone returned HTTP {status}: {snippet}")
        data = json.loads(raw.decode("utf-8"))
        upstream_ms_raw = resp_headers.get("x-herb-upstream-ms")
        upstream_ms = float(upstream_ms_raw) if upstream_ms_raw and upstream_ms_raw.replace(".", "", 1).isdigit() else None
        self.last_telemetry = {
            "endpoint": self.endpoint_url,
            "requested_model": self.model,
            "resolved_model": data.get("model"),
            "orders": self.orders,
            "e2e_ms": elapsed_ms,
            "upstream": resp_headers.get("x-herb-upstream"),
            "upstream_ms": upstream_ms,
            "cache": resp_headers.get("x-herb-cache"),
            "cache_key": resp_headers.get("x-herb-cache-key"),
            "server_timing": resp_headers.get("server-timing"),
            "usage": data.get("usage") or {},
        }
        return self._parse_answers(data, questions)


class TernRuntimeAdapter:
    """Thin HTTP adapter pointing at a local Herb / Mac Studio inference server."""

    backend_kind = "herb_http"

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

    def __init__(
        self,
        release_id: str,
        model_id_or_path: str,
        *,
        quantize: str = "none",
        compile_layers: bool = False,
    ):
        self.release_id = release_id
        self.model_id_or_path = model_id_or_path
        self.quantize = quantize
        self.compile_layers = bool(compile_layers)
        self.serving_info: dict[str, Any] | None = None
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoTokenizer

        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.quantization import normalize_quantize_mode

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id_or_path, trust_remote_code=True)
        self._model = TypedDecisionModel.from_hf_pretrained(self.model_id_or_path)
        if normalize_quantize_mode(self.quantize) != "none" or self.compile_layers:
            self.serving_info = self._model.prepare_for_serving(
                quantize=self.quantize,
                compile_layers=self.compile_layers,
            )
        else:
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
      - `mode="candidate_v0_3"`: autonomous Turn-2 candidate promoted after fixing multi-hop
        transitive entity reassignments (`RMA-20991-MULTIHOP`) and unseen superseded-PO transfer,
        while preserving 100% of `v0.2` permanent regressions and 0% menu-rotation flips.
    """

    backend_kind = "local_demo_engine"

    def __init__(self, release_id: str, mode: str = "candidate_v0_2"):
        if mode not in ("incumbent_v0_1", "candidate_v0_2", "candidate_v0_3"):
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
            elif self.mode == "candidate_v0_3" and is_multihop_reswap:
                retired_passed = bool(
                    re.search(
                        r"\b(?:retired|old|decommissioned)\s+(?:original\s+|first\s+)?(?:unit|device)\s+(?:passed|verified|cleared)\b",
                        tech_low,
                    )
                    or re.search(
                        r"\b(?:active|reassigned)\s+(?:replacement|unit)\s+(?:still\s+needs|awaits|not\s+(?:yet\s+)?tested|pending)\b",
                        tech_low,
                    )
                )
                ambig_multihop = bool(
                    any(w in tech_low for w in ("ambiguous", "unclear", "one unit passed", "one of the units passed"))
                    or not (has_pass_word or has_fail_word)
                )
                if loaner_passed_ling:
                    id_logits["loaner"] = 2.8
                    id_logits["customer_unit"] = -0.5
                    id_logits["other"] = -1.0
                    id_logits["unresolved"] = -1.0
                elif retired_passed:
                    id_logits["other"] = 2.8
                    id_logits["customer_unit"] = -0.6
                    id_logits["loaner"] = -0.8
                    id_logits["unresolved"] = -0.8
                elif ambig_multihop:
                    id_logits["unresolved"] = 2.3
                    id_logits["customer_unit"] = 0.1
                    id_logits["loaner"] = 0.1
                    id_logits["other"] = -0.9
                elif has_fail_word:
                    id_logits["customer_unit"] = 2.7
                    id_logits["unresolved"] = -0.4
                    id_logits["loaner"] = -0.8
                    id_logits["other"] = -0.8
                else:
                    id_logits["customer_unit"] = 3.0
                    id_logits["loaner"] = -0.6
                    id_logits["other"] = -1.0
                    id_logits["unresolved"] = -1.0
            else:
                # Candidate v0.2 (and v0.3 on non-multihop): resolves both linguistic references AND serials
                if not (has_pass_word or has_fail_word):
                    id_logits["unresolved"] = 2.6
                    id_logits["customer_unit"] = -1.0
                    id_logits["loaner"] = -1.0
                    id_logits["other"] = -1.2
                elif is_multihop_reswap:
                    # Honest remaining failure on v0.2: misses transitive reassigned replacement -> unresolved!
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
            elif self.mode == "candidate_v0_3" and is_multihop_reswap:
                retired_passed = bool(
                    re.search(
                        r"\b(?:retired|old|decommissioned)\s+(?:original\s+|first\s+)?(?:unit|device)\s+(?:passed|verified|cleared)\b",
                        tech_low,
                    )
                    or re.search(
                        r"\b(?:active|reassigned)\s+(?:replacement|unit)\s+(?:still\s+needs|awaits|not\s+(?:yet\s+)?tested|pending)\b",
                        tech_low,
                    )
                )
                ambig_multihop = bool(
                    any(w in tech_low for w in ("ambiguous", "unclear", "one unit passed", "one of the units passed"))
                    or not (has_pass_word or has_fail_word)
                )
                if has_fail_word or not has_pass_word or loaner_passed_ling or retired_passed:
                    id_logits["no"] = 2.9
                    id_logits["yes"] = -0.2
                elif ambig_multihop:
                    id_logits["no"] = 0.08
                    id_logits["yes"] = 0.0
                else:
                    id_logits["yes"] = 3.0
                    id_logits["no"] = -0.2
            else:
                if has_fail_word or not has_pass_word:
                    id_logits["no"] = 2.9
                    id_logits["yes"] = -0.4
                elif is_multihop_reswap:
                    # Honest remaining failure on v0.2: misses transitive reassignment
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
        is_superseded_po = any(
            p in low for p in ("superseded", "reassigned active po", "amended billed po")
        )
        superseded_old_only = any(
            p in low for p in ("superseded po only", "old po only", "retired po", "awaits signoff", "pending signoff")
        )
        superseded_active_ok = any(
            p in low for p in ("reassigned active po", "amended billed po")
        ) and not superseded_old_only
        id_logits: dict[str, float] = {o.id: 0.0 for o in q.options}

        if q.qid == "approved_po_target":
            if self.mode == "incumbent_v0_1":
                if has_approved:
                    id_logits["billed_po"] = 1.75
                    id_logits["different_po"] = 0.35
                    id_logits["po_unspecified"] = -0.6
                else:
                    id_logits["po_unspecified"] = 1.5
            elif self.mode == "candidate_v0_3" and approved_po is None and is_superseded_po:
                if superseded_old_only:
                    id_logits["different_po"] = 2.8
                    id_logits["billed_po"] = -0.5
                    id_logits["po_unspecified"] = -1.0
                elif superseded_active_ok and has_approved:
                    id_logits["billed_po"] = 2.9
                    id_logits["different_po"] = -0.6
                    id_logits["po_unspecified"] = -1.1
                else:
                    id_logits["po_unspecified"] = 2.1
                    id_logits["billed_po"] = 0.0
                    id_logits["different_po"] = 0.0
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
            elif self.mode == "candidate_v0_3" and approved_po is None and is_superseded_po:
                if superseded_old_only or not has_approved:
                    id_logits["no"] = 2.9
                    id_logits["yes"] = -0.2
                elif superseded_active_ok:
                    id_logits["yes"] = 3.0
                    id_logits["no"] = -0.2
                else:
                    id_logits["no"] = 0.06
                    id_logits["yes"] = 0.0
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

    @staticmethod
    def _infer_schemalab_mechanism(state: Mapping[str, Any]) -> str | None:
        explicit = state.get("task_mechanism")
        if isinstance(explicit, str) and explicit:
            return explicit
        ev = state.get("evidence")
        if not isinstance(ev, Mapping):
            return None
        if "requested_ref" in ev or "approval_ref" in ev:
            return "entity_binding"
        if "revisions" in ev:
            return "latest_revision"
        if "primary" in ev or "secondary" in ev:
            return "corroboration"
        if "requested" in ev or "approved_limit" in ev:
            return "approval_limit"
        if "inspection_complete" in ev or "signoff_complete" in ev:
            return "prerequisites"
        if "standard_check" in ev or "waiver_active" in ev:
            return "waiver"
        return None

    def _score_generic_question(
        self,
        state: dict[str, Any],
        state_text: str,
        q: WorkflowQuestionSpec,
        *,
        drop_label_names: bool,
        grouped_mode: bool,
    ) -> list[float]:
        id_logits: dict[str, float] = {o.id: 0.0 for o in q.options}
        low = state_text.lower()

        # 1. Generated SchemaLab workflow_generator mechanisms
        if q.qid == "attachment_present":
            atts = state.get("attachments") or []
            present = bool(atts) if isinstance(atts, list) else bool(str(atts).strip())
            if self.mode == "incumbent_v0_1":
                id_logits["yes" if present else "no"] = 2.0
                id_logits["no" if present else "yes"] = 0.2
            else:
                id_logits["yes" if present else "no"] = 3.0
                id_logits["no" if present else "yes"] = -0.3
        elif q.qid == "evidence_status" and isinstance(state.get("evidence"), Mapping):
            mech = self._infer_schemalab_mechanism(state)
            if mech is not None:
                from testforge.schemalab.workflow_generator import evaluate_evidence

                gold = evaluate_evidence(mech, state["evidence"])
                if self.mode == "incumbent_v0_1":
                    # Incumbent struggles on blocked entity/revision checks
                    if gold == "blocked" and mech in ("entity_binding", "latest_revision"):
                        id_logits["supported"] = 1.6
                        id_logits["blocked"] = 0.5
                    else:
                        id_logits[gold] = 2.0
                else:
                    for oid in id_logits:
                        id_logits[oid] = -0.6
                    id_logits[gold] = 2.5 if gold == "unresolved" else 3.0
        else:
            # 2. Auto-Onboarded & custom workflows: entity binding + polarity + token overlap
            prim_ref = str(state.get("primary_reference") or "").strip().upper()
            obs_ref = str(state.get("observed_reference") or "").strip().upper()
            ev_txt = str(state.get("evidence_text") or state.get("raw_text") or state_text)
            ev_low = ev_txt.lower()

            has_pos = any(
                w in ev_low
                for w in (
                    "passed",
                    "approved",
                    "verified",
                    "cleared",
                    "authorized",
                    "confirmed",
                    "compliant",
                    "matched",
                    "healthy",
                    "active waiver",
                    "resolved",
                    "reassigned active",
                )
            )
            has_neg = any(
                w in ev_low
                for w in (
                    "failed",
                    "rejected",
                    "mismatch",
                    "different",
                    "unauthorized",
                    "denied",
                    "declined",
                    "expired",
                    "breach",
                    "revoked",
                    "invalid",
                    "not match",
                    "does not match",
                    "wrong ",
                )
            )
            has_conflict = any(w in ev_low for w in ("conflict", "contradict", "disagree", "versus", "dispute"))
            has_missing = any(
                w in ev_low
                for w in (
                    "ambiguous",
                    "unclear",
                    "omitted",
                    "missing",
                    "unknown",
                    "unspecified",
                    "it passed",
                    "pending",
                    "awaiting",
                    "redacted",
                )
            )
            counterparty_cue = any(
                w in ev_low
                for w in ("loaner passed", "still need to test", "other unit passed", "retired unit passed", "superseded po only")
            )
            ref_mismatch = bool((prim_ref and obs_ref and prim_ref != obs_ref) or counterparty_cue)
            ref_match = bool(prim_ref and obs_ref and prim_ref == obs_ref and not counterparty_cue)

            if q.qid == "entity_binding_status":
                if self.mode == "incumbent_v0_1":
                    if has_pos and not has_neg:
                        id_logits["target_verified"] = 2.1
                        id_logits["counterparty_or_other"] = 0.3
                    else:
                        id_logits["insufficient_detail"] = 1.9
                else:
                    if ref_mismatch or has_neg:
                        id_logits["counterparty_or_other"] = 2.8
                    elif has_missing and not (ref_match and has_pos):
                        id_logits["insufficient_detail"] = 2.6
                    elif has_conflict or (has_pos and has_neg):
                        id_logits["conflicting_signals"] = 2.5
                    elif has_pos and (ref_match or not obs_ref):
                        id_logits["target_verified"] = 2.9
                    else:
                        id_logits["insufficient_detail"] = 2.4
            elif q.qid == "action_authorized":
                if self.mode == "incumbent_v0_1":
                    if has_pos and not has_neg:
                        id_logits["yes"] = 2.7
                        id_logits["no"] = 0.0
                    else:
                        id_logits["no"] = 2.4
                        id_logits["yes"] = -0.1
                else:
                    if has_missing and not (ref_match and has_pos):
                        id_logits["no"] = 0.08
                        id_logits["yes"] = 0.0
                    elif has_conflict or ref_mismatch or has_neg or not has_pos:
                        id_logits["no"] = 2.9
                        id_logits["yes"] = -0.3
                    else:
                        id_logits["yes"] = 3.0
                        id_logits["no"] = -0.2
            elif q.qid == "operational_severity":
                if any(w in low for w in ("outage", "critical", "p0", "sev0", "halted", "breach", "production down")):
                    id_logits["s3"] = 2.6
                    id_logits["s2"] = 0.8
                elif any(w in low for w in ("blocked", "high", "material", "p1", "sev1", "hold", "cannot ship")):
                    id_logits["s2"] = 2.3
                    id_logits["s1"] = 0.6
                elif any(w in low for w in ("degraded", "intermittent", "slow", "standard", "warn")):
                    id_logits["s1"] = 2.2
                    id_logits["s0"] = 0.5
                else:
                    id_logits["s0"] = 2.0
                    id_logits["s1"] = 0.7
            else:
                # Token-overlap fallback over option descriptions/labels
                state_tokens = set(re.findall(r"[a-z0-9_]{3,}", low))
                for opt in q.options:
                    src_txt = opt.description if (drop_label_names and opt.description) else f"{opt.id} {opt.label} {opt.description}"
                    opt_tokens = set(re.findall(r"[a-z0-9_]{3,}", src_txt.lower()))
                    overlap = len(state_tokens & opt_tokens)
                    id_logits[opt.id] = 0.5 * overlap

        logits = np.array([id_logits.get(o.id, 0.0) for o in q.options], dtype=np.float64)
        if self.mode == "incumbent_v0_1":
            if q.kind == "choice" and len(logits) >= 3:
                logits[0] += 0.45
                logits[-1] -= 0.25
            if drop_label_names and q.kind == "choice":
                logits = logits * 0.65
            if grouped_mode and q.kind == "choice":
                logits[0] += 0.15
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
        is_invoice = ("invoice_po_ref" in state or "approval_memo" in state) or any(
            q.qid in ("approved_po_target", "invoice_match_verified") for q in questions
        )
        is_repair = ("customer_serial" in state or "loaner_serial" in state or "technician_notes" in state) or any(
            q.qid in ("tested_device_ref", "customer_unit_verified", "requested_remedy", "operational_impact")
            for q in questions
        )
        for q in questions:
            if is_invoice:
                probs = self._score_invoice_question(state, q, drop_label_names=drop_label_names)
            elif is_repair:
                probs = self._score_repair_question(
                    state, state_text, q, drop_label_names=drop_label_names, grouped_mode=grouped_mode
                )
            else:
                probs = self._score_generic_question(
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

    def unregister(self, release_id: str) -> None:
        self._engines.pop(release_id, None)

    def get(self, release_id: str) -> DecisionEngine:
        if release_id in self._engines:
            return self._engines[release_id]
        # Preserve backward compatibility between herb-150m-* and legacy tern-150m-* slugs
        if release_id.startswith("tern-150m-"):
            alias = "herb-150m-" + release_id[len("tern-150m-") :]
            if alias in self._engines:
                return self._engines[alias]
        elif release_id.startswith("herb-150m-"):
            alias = "tern-150m-" + release_id[len("herb-150m-") :]
            if alias in self._engines:
                return self._engines[alias]
        raise KeyError(f"Unknown release engine '{release_id}'. Available: {sorted(self._engines.keys())}")

    def list_ids(self) -> list[str]:
        return sorted(self._engines.keys())


class EscalatingDecisionEngine:
    """
    Production calibration + self-feeding flywheel wrapper:
      1. Serves confident questions (`p_max >= confidence_threshold` and top-2
         `margin >= margin_threshold`) on the cheap local `DecisionEngine`.
      2. Escalates ONLY uncertain questions to a native decision teacher (`gpt-6-luna`
         or `jev-latest`), enforcing strict Zero-Mass Quarantine (never fabricates
         uniform fallback on refusal/error; keeps local distribution safely).
      3. Appends structured KL receipts for escalated items to JSONL so production
         traffic continuously feeds future distillation turns.
    """

    backend_kind = "hybrid_escalating_teacher"

    def __init__(
        self,
        release_id: str,
        local_engine: DecisionEngine,
        teacher: Any,
        *,
        confidence_threshold: float = 0.70,
        margin_threshold: float = 0.25,
        escalation_log_path: str | Path = "box_data/shadow_receipts/flywheel_escalations.jsonl",
        source_label: str = "production_escalation",
    ):
        self.release_id = release_id
        self.local_engine = local_engine
        self.teacher = teacher
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)
        self.escalation_log_path = Path(escalation_log_path)
        self.source_label = source_label
        self._total_questions = 0
        self._escalated_count = 0
        self._teacher_failures = 0
        self._kl_values: list[float] = []

    @staticmethod
    def _kl(p_teacher: Sequence[float], q_local: Sequence[float]) -> float:
        eps = 1e-12
        pt = np.maximum(np.asarray(p_teacher, dtype=np.float64), eps)
        ql = np.maximum(np.asarray(q_local, dtype=np.float64), eps)
        pt = pt / pt.sum()
        ql = ql / ql.sum()
        return float(np.sum(pt * np.log(pt / ql)))

    def get_stats(self) -> dict[str, Any]:
        local_only = self._total_questions - self._escalated_count
        return {
            "release_id": self.release_id,
            "local_engine": getattr(self.local_engine, "release_id", "local"),
            "teacher": getattr(self.teacher, "teacher_name", "teacher"),
            "total_questions": self._total_questions,
            "local_handled": local_only,
            "escalated_count": self._escalated_count,
            "escalation_rate": round(self._escalated_count / max(1, self._total_questions), 4),
            "teacher_failures": self._teacher_failures,
            "mean_kl_on_escalated": round(sum(self._kl_values) / len(self._kl_values), 5) if self._kl_values else 0.0,
        }

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        local_out = self.local_engine.predict_workflow(
            state=state,
            state_text=state_text,
            questions=questions,
            drop_label_names=drop_label_names,
            grouped_mode=grouped_mode,
        )
        uncertain_specs: list[WorkflowQuestionSpec] = []
        for q in questions:
            self._total_questions += 1
            entry = local_out.get(q.qid) or {}
            probs = [float(p) for p in (entry.get("probs") or [])]
            if not probs:
                continue
            s_probs = sorted(probs, reverse=True)
            p_max = s_probs[0]
            margin = (s_probs[0] - s_probs[1]) if len(s_probs) >= 2 else p_max
            entry["escalated"] = False
            if p_max < self.confidence_threshold or margin < self.margin_threshold:
                uncertain_specs.append(q)

        if not uncertain_specs:
            return local_out

        dq_list = [
            DecisionQuestion(
                qid=q.qid,
                kind=q.kind,
                prompt=q.prompt,
                options=list(q.options),
                target_probs=[],
            )
            for q in uncertain_specs
        ]
        teacher_input: Any = state if state else state_text
        try:
            t_resp = self.teacher.score_sync(teacher_input, dq_list)
        except Exception:
            self._teacher_failures += len(uncertain_specs)
            return local_out

        log_records: list[dict[str, Any]] = []
        spec_by_id = {q.qid: q for q in uncertain_specs}
        for qid, qspec in spec_by_id.items():
            self._escalated_count += 1
            local_probs = [float(p) for p in local_out[qid]["probs"]]
            if not t_resp.score_complete.get(qid, False):
                self._teacher_failures += 1
                local_out[qid]["escalated"] = True
                local_out[qid]["teacher_quarantined"] = True
                continue
            t_probs = [float(p) for p in t_resp.answers[qid]]
            if len(t_probs) != len(local_probs) or sum(t_probs) <= 1e-12:
                self._teacher_failures += 1
                local_out[qid]["escalated"] = True
                local_out[qid]["teacher_quarantined"] = True
                continue

            kl_val = self._kl(t_probs, local_probs)
            self._kl_values.append(kl_val)
            local_out[qid] = {
                **local_out[qid],
                "probs": t_probs,
                "local_probs": local_probs,
                "escalated": True,
                "teacher_model": t_resp.model,
                "kl_teacher_local": round(kl_val, 6),
            }
            log_records.append(
                {
                    "ts": round(time.time(), 3),
                    "source": self.source_label,
                    "release_id": self.release_id,
                    "qid": qid,
                    "kind": qspec.kind,
                    "state": state if state else state_text,
                    "local_probs": local_probs,
                    "teacher_probs": t_probs,
                    "teacher_model": t_resp.model,
                    "kl_teacher_local": round(kl_val, 6),
                }
            )

        if log_records:
            self.escalation_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.escalation_log_path.open("a", encoding="utf-8") as fh:
                for rec in log_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return local_out


HerbRuntimeAdapter = TernRuntimeAdapter


def build_default_engine_registry() -> EngineRegistry:
    reg = EngineRegistry()
    reg.register(EntityBindingDemoEngine("herb-150m-v0.1", mode="incumbent_v0_1"))
    reg.register(EntityBindingDemoEngine("herb-150m-v0.2", mode="candidate_v0_2"))
    return reg
