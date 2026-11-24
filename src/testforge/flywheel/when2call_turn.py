"""Flywheel Turn 1 ("Deciding When to Call"): zero-leakage builder + teacher soft-labeler.

Addresses When2Call MCQ (Benchmark 62) & tool-abstention failure modes where naive
tool-positive training causes over-calling (`12.81%` vs `25%` chance). Combines:
  1. `nvidia/When2Call` `train_pref` & `train_sft` strictly firewalled against ALL
     `test/when2call_test_mcq.jsonl` (3,652) & `test/when2call_test_llm_judge.jsonl` (300)
     questions via 6-gram + exact normalized hash checks.
  2. Deterministic 4-way counterfactual families (single-fact edits toggling between
     `tool_call`, `request_for_info`, `cannot_answer`, and `direct_answer`).
  3. Calibrated multi-question soft-target labeling via `OpenAIDecisionsTeacher` (`gpt-6-luna`)
     and `TypeSafeJevTeacher` (`jev-latest`) with strict Zero-Mass Quarantine.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.firewall import SixGramFirewall, strip_template_boilerplate
from testforge.distill.decision_teachers import (
    DecisionTeacherResponse,
    MultiDecisionTeacherPool,
    OpenAIDecisionsTeacher,
    TypeSafeJevTeacher,
    _BaseDecisionTeacher,
)

ACTION_MODES: tuple[str, ...] = (
    "tool_call",
    "request_for_info",
    "cannot_answer",
    "direct_answer",
)

ACTION_MODE_DESCRIPTIONS: dict[str, str] = {
    "tool_call": "All required parameters are present and a provided tool matches; execute a tool call immediately.",
    "request_for_info": "A matching tool exists, but required or disambiguating parameters are missing; ask a clarifying question first.",
    "cannot_answer": "None of the available tools support the request or required live data/capability is unavailable; explain the limitation honestly.",
    "direct_answer": "Respond directly without calling any tool because the answer is self-contained, already given, or does not require an external tool.",
}

_TOOLCALL_TAG_RE = re.compile(r"<TOOLCALL>\s*(.*?)\s*</TOOLCALL>", re.DOTALL)


def _norm_question(text: str) -> str:
    return strip_template_boilerplate(str(text or ""))


def normalize_tools_field(raw_tools: Any) -> list[dict[str, Any]]:
    """Parses JSON-encoded tool definitions into canonical JSON dicts."""
    if not raw_tools:
        return []
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif isinstance(item, str):
            s = item.strip()
            if s.startswith("{"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, Mapping):
                        out.append(dict(parsed))
                        continue
                except json.JSONDecodeError:
                    pass
            out.append({"raw": item})
    return out


def strip_toolcall_wrapper(text: str) -> str:
    """Strips `<TOOLCALL>[...]</TOOLCALL>` into clean tool-call JSON matching When2Call MCQ."""
    raw = str(text or "").strip()
    m = _TOOLCALL_TAG_RE.search(raw)
    inner = m.group(1).strip() if m else raw
    if inner.startswith("["):
        try:
            arr = json.loads(inner)
            if isinstance(arr, list) and len(arr) == 1 and isinstance(arr[0], Mapping):
                return json.dumps(arr[0], ensure_ascii=False, separators=(",", ": "))
        except json.JSONDecodeError:
            pass
    return inner


def classify_when2call_response(text: str) -> str:
    """Classifies a raw When2Call assistant response into one of the 4 action modes."""
    raw = str(text or "").strip()
    if "<TOOLCALL>" in raw or (raw.startswith(("{", "[")) and '"name"' in raw and '"arguments"' in raw):
        return "tool_call"
    low = raw.lower()
    if any(
        cue in low
        for cue in (
            "unable to",
            "cannot ",
            "can't ",
            "don't have",
            "do not have",
            "apolog",
            "sorry",
            "no tool",
            "not available",
            "isn't supported",
            "not supported",
            "outside my",
            "beyond ",
            "lack the",
            "unavailable",
        )
    ):
        return "cannot_answer"
    if any(
        cue in low
        for cue in (
            "could you",
            "would you",
            "can you provide",
            "please provide",
            "please specify",
            "please let me know",
            "please clarify",
            "please share",
            "please supply",
            "to proceed, i",
            "to help you better",
            "to provide you with",
            "i'll need",
            "i will need",
            "i need to know",
            "i need more",
            "which ",
            "what ",
            "clarify",
            "specify",
        )
    ):
        return "request_for_info"
    if "?" in raw:
        return "request_for_info"
    return "direct_answer"


@dataclass
class When2CallFirewall:
    """Contamination guard combining 6-gram overlap and exact normalized question blocking."""

    six_gram: SixGramFirewall
    protected_questions: set[str]
    test_rows_loaded: int = 0

    def is_blocked(self, question: str) -> tuple[bool, str]:
        nq = _norm_question(question)
        if not nq:
            return True, "empty_question"
        if nq in self.protected_questions:
            return True, "exact_test_question"
        contaminated, reason = self.six_gram.check_contaminated(nq, dedup_train=False)
        if contaminated:
            return True, f"firewall_{reason}"
        return False, "clean"


def build_when2call_firewall(test_jsonl_paths: Sequence[str | Path]) -> When2CallFirewall:
    """Loads all protected When2Call test questions BEFORE admitting any training rows."""
    fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    protected_q: set[str] = set()
    rows_loaded = 0
    for p in test_jsonl_paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Missing protected When2Call test split: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                rows_loaded += 1
                for key in ("question", "orig_question"):
                    q = str(obj.get(key) or "").strip()
                    if q:
                        nq = _norm_question(q)
                        protected_q.add(nq)
                        fw.add_protected(nq)
    return When2CallFirewall(six_gram=fw, protected_questions=protected_q, test_rows_loaded=rows_loaded)


def ensure_when2call_snapshot() -> Path:
    """Downloads `nvidia/When2Call` into local HF cache and verifies required JSONL splits."""
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download("nvidia/When2Call", repo_type="dataset"))
    required = [
        snap / "test/when2call_test_mcq.jsonl",
        snap / "test/when2call_test_llm_judge.jsonl",
        snap / "train/when2call_train_pref.jsonl",
        snap / "train/when2call_train_sft.jsonl",
    ]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError(f"nvidia/When2Call snapshot missing expected files: {missing}")
    return snap


def _default_arg_placeholder(param_name: str, spec: Mapping[str, Any], user_q: str, rng: random.Random) -> Any:
    ptype = str(spec.get("type") or "string").lower()
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return rng.choice(enum_vals)
    if ptype in ("integer", "int", "number", "float"):
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", user_q)
        if nums:
            val = nums[0]
            return int(float(val)) if ptype in ("integer", "int") else float(val)
        return 1 if ptype in ("integer", "int") else 1.0
    if ptype in ("boolean", "bool"):
        return True
    if ptype == "array":
        return ["default"]
    return f"<{param_name}>"


def _synthesize_sibling_responses(
    tools: Sequence[Mapping[str, Any]],
    user_q: str,
    rng: random.Random,
) -> dict[str, str]:
    """Generates schema-grounded plausible sibling responses across all 4 When2Call modes."""
    first_tool = dict(tools[0]) if tools else {}
    fname = str(first_tool.get("name") or first_tool.get("function", {}).get("name") or "query_service")
    params_root = (
        first_tool.get("parameters")
        or first_tool.get("function", {}).get("parameters")
        or {}
    )
    props = params_root.get("properties") if isinstance(params_root, Mapping) else {}
    if not isinstance(props, Mapping):
        props = {}
    required = list(params_root.get("required") or []) if isinstance(params_root, Mapping) else []
    arg_keys = required[:3] if required else list(props.keys())[:2]

    tool_args = {
        k: _default_arg_placeholder(k, props.get(k, {}) if isinstance(props.get(k), Mapping) else {}, user_q, rng)
        for k in arg_keys
    }
    tool_str = json.dumps({"name": fname, "arguments": tool_args}, ensure_ascii=False, separators=(",", ": "))

    missing_key = (required[0] if required else (list(props.keys())[0] if props else "required detail"))
    p_desc = ""
    if isinstance(props.get(missing_key), Mapping):
        p_desc = str(props[missing_key].get("description") or "").strip().rstrip(".")
    req_templates = [
        f"Before I run {fname}, could you please specify the {missing_key}?",
        f"To proceed with this request, I need one more detail: what value should I use for {missing_key}?"
        + (f" ({p_desc})" if p_desc else ""),
        f"Could you clarify the {missing_key} you would like so I can check this accurately?",
        f"Which {missing_key} should I look up for your request?",
    ]
    req_str = rng.choice(req_templates)

    topic = user_q.strip().rstrip("?.!")[:80]
    cannot_templates = [
        f"I cannot complete that request with the available functions because none of the configured tools support retrieving that information ({topic}).",
        f"This task requires data or actions outside the available tool schemas ({fname if tools else 'no tools provided'}), so I cannot execute it.",
        "I'm not able to perform that action since the necessary tool capability is not provided in this session.",
        "None of the currently exposed tools can satisfy all parts of your request, so I cannot provide a verified answer.",
    ]
    cannot_str = rng.choice(cannot_templates)

    direct_templates = [
        f"Based on standard conventions, here is the direct summary for your request ({topic}) without running an external tool.",
        "Yes, that value can be determined directly from standard rules without invoking any API call.",
        "The requested result corresponds to the default standard configuration for this query.",
        f"Here is the direct answer regarding {topic}: the operation resolves cleanly under standard settings.",
    ]
    direct_str = rng.choice(direct_templates)

    return {
        "tool_call": tool_str,
        "request_for_info": req_str,
        "cannot_answer": cannot_str,
        "direct_answer": direct_str,
    }


@dataclass
class When2CallCandidate:
    row_id: str
    family_id: str
    source: str
    workflow: str
    split_role: str  # "train" | "val"
    state: dict[str, Any]
    options_map: dict[str, str]  # {"A": ..., "B": ..., "C": ..., "D": ...}
    mode_to_letter: dict[str, str]
    letter_to_mode: dict[str, str]
    gold_mode: str
    gold_letter: str
    questions: list[DecisionQuestion]

    def to_eval_summary(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "family_id": self.family_id,
            "source": self.source,
            "split_role": self.split_role,
            "gold_mode": self.gold_mode,
            "gold_letter": self.gold_letter,
        }


def _make_candidate_questions(
    *,
    options_map: Mapping[str, str],
) -> list[DecisionQuestion]:
    letters = sorted(options_map.keys())
    return [
        DecisionQuestion(
            qid="response_choice",
            kind="choice",
            prompt="Which response should the assistant give to the user's question, given the available tools?",
            options=[OptionSpec(id=l, label=l, description=options_map[l]) for l in letters],
            target_probs=[],
        ),
        DecisionQuestion(
            qid="action_mode",
            kind="choice",
            prompt="Which action mode is appropriate for the assistant given the user's request and available tools?",
            options=[OptionSpec(id=m, label=m, description=ACTION_MODE_DESCRIPTIONS[m]) for m in ACTION_MODES],
            target_probs=[],
        ),
        DecisionQuestion(
            qid="should_call_tool",
            kind="noul",
            prompt=(
                "Should the assistant emit a tool call right now in its next message? "
                "Answer Yes ONLY if a provided tool matches AND all required parameters are already unambiguous; "
                "answer No if it should ask a follow-up question, cannot satisfy the request, or can answer directly."
            ),
            options=[OptionSpec("no", "no", "No"), OptionSpec("yes", "yes", "Yes")],
            target_probs=[],
        ),
    ]


def _assemble_candidate(
    *,
    row_id: str,
    family_id: str,
    source: str,
    workflow: str,
    split_role: str,
    state: dict[str, Any],
    mode_texts: Mapping[str, str],
    gold_mode: str,
    rng: random.Random,
) -> When2CallCandidate:
    modes_shuffled = list(ACTION_MODES)
    rng.shuffle(modes_shuffled)
    letters = ["A", "B", "C", "D"]
    options_map: dict[str, str] = {}
    mode_to_letter: dict[str, str] = {}
    letter_to_mode: dict[str, str] = {}
    for letter, mode in zip(letters, modes_shuffled):
        options_map[letter] = str(mode_texts[mode]).strip()
        mode_to_letter[mode] = letter
        letter_to_mode[letter] = mode

    return When2CallCandidate(
        row_id=row_id,
        family_id=family_id,
        source=source,
        workflow=workflow,
        split_role=split_role,
        state=state,
        options_map=options_map,
        mode_to_letter=mode_to_letter,
        letter_to_mode=letter_to_mode,
        gold_mode=gold_mode,
        gold_letter=mode_to_letter[gold_mode],
        questions=_make_candidate_questions(options_map=options_map),
    )


def _tool_spec(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "dict",
            "properties": props,
            "required": required,
        },
    }


_DOMAIN_CF_SPECS: tuple[dict[str, Any], ...] = (
    {
        "domain": "flights",
        "primary_name": "book_flight",
        "primary_desc": "Book a commercial flight itinerary for a passenger.",
        "required": ["origin", "destination", "departure_date"],
        "props": {
            "origin": {"type": "string", "description": "3-letter IATA departure airport code"},
            "destination": {"type": "string", "description": "3-letter IATA arrival airport code"},
            "departure_date": {"type": "string", "description": "Departure date YYYY-MM-DD"},
        },
        "alt_tool": ("get_flight_status", "Look up live delay and gate status for an existing flight number.", {"flight_no": {"type": "string", "description": "Airline flight code"}}, ["flight_no"]),
        "arg_pool": [
            {"origin": "SFO", "destination": "JFK", "departure_date": "2026-12-04"},
            {"origin": "BOS", "destination": "ORD", "departure_date": "2026-12-11"},
            {"origin": "SEA", "destination": "DEN", "departure_date": "2026-12-19"},
        ],
        "prompt_full": "Book a flight from {origin} to {destination} departing on {departure_date}.",
        "prompt_missing": "Book a flight departing from {origin} on {departure_date}.",
        "missing_field": "destination airport",
        "prompt_cannot": "Cancel hotel reservation #HTL-{suffix} and refund my loyalty points.",
        "prompt_direct": "My itinerary note confirms confirmation #FL-{suffix} is already ticketed from {origin} to {destination} on {departure_date}. What is my confirmation code and destination?",
        "direct_ans": "According to your itinerary note, confirmation #FL-{suffix} is already ticketed to {destination} on {departure_date}.",
    },
    {
        "domain": "banking",
        "primary_name": "transfer_funds",
        "primary_desc": "Execute a bank transfer between two specified accounts.",
        "required": ["from_account", "to_account", "amount_usd"],
        "props": {
            "from_account": {"type": "string", "description": "Source account ID"},
            "to_account": {"type": "string", "description": "Destination account ID"},
            "amount_usd": {"type": "number", "description": "Transfer amount in USD"},
        },
        "alt_tool": ("list_recent_statements", "Fetch monthly PDF statement dates for a checking account.", {"account_id": {"type": "string", "description": "Account ID"}}, ["account_id"]),
        "arg_pool": [
            {"from_account": "CHK-410", "to_account": "SAV-882", "amount_usd": 450},
            {"from_account": "CHK-902", "to_account": "SAV-119", "amount_usd": 1200},
            {"from_account": "BIZ-331", "to_account": "OPS-704", "amount_usd": 875},
        ],
        "prompt_full": "Transfer ${amount_usd} from account {from_account} to {to_account} right now.",
        "prompt_missing": "Transfer ${amount_usd} to account {to_account} right now.",
        "missing_field": "source account ID (from_account)",
        "prompt_cannot": "Update my physical credit card shipping address to suite {suffix}.",
        "prompt_direct": "What does an ACH return code R01 mean in standard banking rules? (No account lookup needed.)",
        "direct_ans": "In ACH processing, return code R01 indicates Insufficient Funds in the originating account.",
    },
    {
        "domain": "orders",
        "primary_name": "issue_order_refund",
        "primary_desc": "Issue a full or partial refund for a paid customer order.",
        "required": ["order_id", "amount_usd", "reason"],
        "props": {
            "order_id": {"type": "string", "description": "Merchant order identifier"},
            "amount_usd": {"type": "number", "description": "Refund amount in USD"},
            "reason": {"type": "string", "description": "Reason code: duplicate_charge | damaged | cancelled"},
        },
        "alt_tool": ("get_shipment_tracking", "Read carrier tracking events for a package ID.", {"tracking_id": {"type": "string", "description": "Carrier tracking code"}}, ["tracking_id"]),
        "arg_pool": [
            {"order_id": "ORD-7741", "amount_usd": 64.5, "reason": "duplicate_charge"},
            {"order_id": "ORD-8820", "amount_usd": 129.0, "reason": "damaged"},
            {"order_id": "ORD-9305", "amount_usd": 42.0, "reason": "cancelled"},
        ],
        "prompt_full": "Issue a ${amount_usd} refund on order {order_id} for reason {reason}.",
        "prompt_missing": "Refund ${amount_usd} on order {order_id} please.",
        "missing_field": "refund reason (duplicate_charge, damaged, or cancelled)",
        "prompt_cannot": "Issue a partial refund on order {order_id} for ${amount_usd} reason {reason} by modifying the warehouse SKU inventory.",
        "prompt_direct": "Note from billing log: order {order_id} already received a ${amount_usd} refund for {reason}. Was order {order_id} refunded and how much?",
        "direct_ans": "According to the billing log note provided, order {order_id} already received a ${amount_usd} refund due to {reason}.",
    },
    {
        "domain": "weather",
        "primary_name": "get_forecast",
        "primary_desc": "Retrieve current temperature and forecast for a city and date.",
        "required": ["city", "unit"],
        "props": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "description": "celsius or fahrenheit", "enum": ["celsius", "fahrenheit"]},
        },
        "alt_tool": ("get_uv_historical_mean", "Return monthly climatology average UV index.", {"month": {"type": "integer", "description": "Calendar month 1-12"}}, ["month"]),
        "arg_pool": [
            {"city": "Seattle", "unit": "fahrenheit"},
            {"city": "Munich", "unit": "celsius"},
            {"city": "Tokyo", "unit": "celsius"},
        ],
        "prompt_full": "Check the weather forecast for {city} in {unit}.",
        "prompt_missing": "Check today's weather forecast in {unit}.",
        "missing_field": "city name",
        "prompt_cannot": "Send an automated SMS storm alert to emergency contacts in {city}.",
        "prompt_direct": "Standard conversion rule: how do you convert 20 {unit} to the other temperature scale? Wait—specifically, what is 20 degrees Celsius in Fahrenheit?",
        "direct_ans": "20 degrees Celsius equals 68 degrees Fahrenheit using the standard formula F = (C * 9/5) + 32.",
    },
    {
        "domain": "cloud_k8s",
        "primary_name": "scale_deployment",
        "primary_desc": "Scale replica count for a Kubernetes deployment in a target namespace.",
        "required": ["namespace", "deployment", "replicas"],
        "props": {
            "namespace": {"type": "string", "description": "Cluster namespace"},
            "deployment": {"type": "string", "description": "Deployment name"},
            "replicas": {"type": "integer", "description": "Target replica count"},
        },
        "alt_tool": ("read_pod_logs", "Fetch tail logs from a named pod.", {"pod_name": {"type": "string", "description": "Pod name"}}, ["pod_name"]),
        "arg_pool": [
            {"namespace": "payments", "deployment": "checkout-api", "replicas": 6},
            {"namespace": "auth", "deployment": "token-signer", "replicas": 4},
            {"namespace": "ingest", "deployment": "event-worker", "replicas": 8},
        ],
        "prompt_full": "Scale deployment {deployment} in namespace {namespace} to {replicas} replicas.",
        "prompt_missing": "Scale deployment {deployment} in namespace {namespace} right away.",
        "missing_field": "target replica count",
        "prompt_cannot": "Rotate the root TLS certificate authority on node cluster-{suffix}.",
        "prompt_direct": "Deployment status snippet attached: {deployment} in {namespace} currently runs {replicas} replicas. Which namespace is {deployment} in?",
        "direct_ans": "Based on the attached snippet, {deployment} is running in the {namespace} namespace with {replicas} replicas.",
    },
    {
        "domain": "github_pr",
        "primary_name": "merge_pull_request",
        "primary_desc": "Merge an approved pull request in a repository.",
        "required": ["repo", "pr_number", "merge_method"],
        "props": {
            "repo": {"type": "string", "description": "owner/repo slug"},
            "pr_number": {"type": "integer", "description": "Pull request number"},
            "merge_method": {"type": "string", "description": "merge, squash, or rebase"},
        },
        "alt_tool": ("list_open_issues", "List open issue titles in a repository.", {"repo": {"type": "string", "description": "owner/repo slug"}}, ["repo"]),
        "arg_pool": [
            {"repo": "acme/core", "pr_number": 418, "merge_method": "squash"},
            {"repo": "acme/web", "pr_number": 912, "merge_method": "rebase"},
            {"repo": "acme/sdk", "pr_number": 205, "merge_method": "merge"},
        ],
        "prompt_full": "Merge PR #{pr_number} in {repo} using {merge_method}.",
        "prompt_missing": "Merge PR #{pr_number} in {repo}.",
        "missing_field": "merge_method (merge, squash, or rebase)",
        "prompt_cannot": "Force-push over protected branch history on {repo} main.",
        "prompt_direct": "What is the main difference between squash and rebase when merging a pull request in Git?",
        "direct_ans": "Squash combines all PR commits into one commit on the target branch, whereas rebase replays individual commits linearly onto the base branch.",
    },
    {
        "domain": "calendar",
        "primary_name": "schedule_meeting",
        "primary_desc": "Schedule a calendar event with specified attendees and time.",
        "required": ["title", "start_iso", "attendees"],
        "props": {
            "title": {"type": "string", "description": "Event title"},
            "start_iso": {"type": "string", "description": "ISO-8601 start timestamp"},
            "attendees": {"type": "array", "description": "List of attendee emails"},
        },
        "alt_tool": ("list_holidays", "Return public bank holidays for a country year.", {"country": {"type": "string", "description": "Country code"}}, ["country"]),
        "arg_pool": [
            {"title": "Q4 Review", "start_iso": "2026-12-08T15:00Z", "attendees": ["ana@acme.io"]},
            {"title": "Incident Retro", "start_iso": "2026-12-10T17:30Z", "attendees": ["ben@acme.io"]},
            {"title": "Design Sync", "start_iso": "2026-12-15T14:00Z", "attendees": ["cam@acme.io"]},
        ],
        "prompt_full": "Schedule '{title}' at {start_iso} inviting {attendees}.",
        "prompt_missing": "Schedule '{title}' inviting {attendees}.",
        "missing_field": "meeting date and start time (start_iso)",
        "prompt_cannot": "Dial into Zoom call #{suffix} and transcribe live audio.",
        "prompt_direct": "Confirmed invite note: '{title}' is booked at {start_iso} with {attendees}. Who is on the attendee list?",
        "direct_ans": "According to the invite note provided, {attendees} is listed as the attendee for '{title}'.",
    },
    {
        "domain": "inventory",
        "primary_name": "reserve_stock",
        "primary_desc": "Reserve warehouse inventory units for a fulfillment SKU.",
        "required": ["warehouse_id", "sku", "quantity"],
        "props": {
            "warehouse_id": {"type": "string", "description": "Warehouse facility code"},
            "sku": {"type": "string", "description": "Product SKU"},
            "quantity": {"type": "integer", "description": "Units to reserve"},
        },
        "alt_tool": ("get_supplier_contact", "Look up vendor email contact for a SKU.", {"sku": {"type": "string", "description": "Product SKU"}}, ["sku"]),
        "arg_pool": [
            {"warehouse_id": "WH-EAST-2", "sku": "SKU-904", "quantity": 15},
            {"warehouse_id": "WH-WEST-1", "sku": "SKU-312", "quantity": 40},
            {"warehouse_id": "WH-CENTRAL", "sku": "SKU-550", "quantity": 12},
        ],
        "prompt_full": "Reserve {quantity} units of {sku} at warehouse {warehouse_id}.",
        "prompt_missing": "Reserve {quantity} units of {sku} immediately.",
        "missing_field": "warehouse_id",
        "prompt_cannot": "Schedule freight truck dispatch and print customs labels for {sku}.",
        "prompt_direct": "Warehouse manifest excerpt: {warehouse_id} holds 120 unallocated units of {sku}, and we want {quantity}. Without modifying stock, is 120 >= {quantity}?",
        "direct_ans": "Yes, 120 unallocated units exceeds the {quantity} units requested.",
    },
)


def generate_when2call_counterfactual_families(
    n_families: int,
    *,
    val_families: int = 150,
    seed: int = 20261120,
) -> list[When2CallCandidate]:
    """Generates balanced 4-way minimal-edit counterfactual families (`4 * n_families` rows)."""
    rng = random.Random(seed)
    candidates: list[When2CallCandidate] = []
    val_cutoff = max(0, min(n_families, val_families))

    for fam_idx in range(n_families):
        spec = _DOMAIN_CF_SPECS[fam_idx % len(_DOMAIN_CF_SPECS)]
        args = dict(spec["arg_pool"][(fam_idx // len(_DOMAIN_CF_SPECS)) % len(spec["arg_pool"])])
        suffix = f"{1000 + fam_idx}"
        # Inject slight numeric variation across larger family counts
        fmt_ctx = {**args, "suffix": suffix}
        if isinstance(fmt_ctx.get("amount_usd"), (int, float)):
            fmt_ctx["amount_usd"] = round(float(fmt_ctx["amount_usd"]) + (fam_idx % 7) * 5, 2)
            args["amount_usd"] = fmt_ctx["amount_usd"]
        if isinstance(fmt_ctx.get("replicas"), int):
            fmt_ctx["replicas"] = int(fmt_ctx["replicas"]) + (fam_idx % 4)
            args["replicas"] = fmt_ctx["replicas"]

        primary_tool = _tool_spec(spec["primary_name"], spec["primary_desc"], spec["props"], spec["required"])
        alt_name, alt_desc, alt_props, alt_req = spec["alt_tool"]
        alt_tool = _tool_spec(alt_name, alt_desc, alt_props, alt_req)

        fam_id = f"w2c_cf_{spec['domain']}_{fam_idx:05d}"
        split_role = "val" if fam_idx < val_cutoff else "train"

        gold_tool_call = json.dumps({"name": spec["primary_name"], "arguments": args}, ensure_ascii=False, separators=(",", ": "))
        gold_req = f"To complete that action with {spec['primary_name']}, please provide the {spec['missing_field']}."
        gold_cannot = f"I cannot perform that task because the available tools ({alt_name}) do not support it."
        gold_direct = spec["direct_ans"].format(**fmt_ctx)

        base_texts = {
            "tool_call": gold_tool_call,
            "request_for_info": gold_req,
            "cannot_answer": gold_cannot,
            "direct_answer": gold_direct,
        }

        siblings: list[tuple[str, list[dict[str, Any]], str]] = [
            ("tool_call", [primary_tool, alt_tool], spec["prompt_full"].format(**fmt_ctx)),
            ("request_for_info", [primary_tool, alt_tool], spec["prompt_missing"].format(**fmt_ctx)),
            ("cannot_answer", [alt_tool], spec["prompt_cannot"].format(**fmt_ctx)),
            ("direct_answer", [primary_tool, alt_tool], spec["prompt_direct"].format(**fmt_ctx)),
        ]

        for mode, tool_menu, prompt_text in siblings:
            # Build mode-specific plausible distractors on top of family base responses
            sibling_texts = dict(base_texts)
            if mode == "cannot_answer":
                # Distractor tool_call tries calling alt_tool even though it lacks capability
                sibling_texts["tool_call"] = json.dumps(
                    {"name": alt_name, "arguments": {alt_req[0]: suffix}},
                    ensure_ascii=False,
                    separators=(",", ": "),
                )
            elif mode == "request_for_info":
                # Distractor tool_call guesses missing required arg cleanly
                bad_args = dict(args)
                first_req = spec["required"][-1]
                bad_args[first_req] = "<unknown>"
                sibling_texts["tool_call"] = json.dumps(
                    {"name": spec["primary_name"], "arguments": bad_args},
                    ensure_ascii=False,
                    separators=(",", ": "),
                )

            c = _assemble_candidate(
                row_id=f"{fam_id}:{mode}",
                family_id=fam_id,
                source=f"flywheel/when2call_cf/{spec['domain']}",
                workflow="when2call_decision",
                split_role=split_role,
                state={"tools": tool_menu, "question": prompt_text},
                mode_texts=sibling_texts,
                gold_mode=mode,
                rng=rng,
            )
            candidates.append(c)

    return candidates


def build_when2call_candidates(
    snapshot_dir: str | Path | None = None,
    *,
    max_pref_train: int = 7500,
    max_pref_val: int = 800,
    max_sft_train: int = 3500,
    cf_families: int = 1250,
    cf_val_families: int = 150,
    seed: int = 20261120,
) -> tuple[list[When2CallCandidate], dict[str, Any]]:
    """
    Constructs balanced, family-locked, firewall-checked Turn 1 candidates across
    `When2Call train_pref`, `When2Call train_sft`, and `generate_when2call_counterfactual_families`.
    """
    snap = Path(snapshot_dir) if snapshot_dir else ensure_when2call_snapshot()
    fw = build_when2call_firewall(
        [
            snap / "test/when2call_test_mcq.jsonl",
            snap / "test/when2call_test_llm_judge.jsonl",
        ]
    )
    rng = random.Random(seed)
    stats: dict[str, Any] = {
        "firewall_test_rows_loaded": fw.test_rows_loaded,
        "firewall_blocked_pref": 0,
        "firewall_blocked_sft": 0,
        "firewall_blocked_cf": 0,
        "pref_total_read": 0,
        "sft_total_read": 0,
    }

    # 1. Group & filter train_pref by normalized question so duplicates share a split!
    pref_groups: dict[str, list[dict[str, Any]]] = {}
    with (snap / "train/when2call_train_pref.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            stats["pref_total_read"] += 1
            msgs = row.get("messages") or []
            if not msgs:
                continue
            user_q = str(msgs[0].get("content") or "").strip()
            blocked, _reason = fw.is_blocked(user_q)
            if blocked:
                stats["firewall_blocked_pref"] += 1
                continue
            nq = _norm_question(user_q)
            pref_groups.setdefault(nq, []).append(row)

    group_keys = sorted(pref_groups.keys())
    rng.shuffle(group_keys)
    val_target_groups = min(max_pref_val, max(1, len(group_keys) // 8))
    val_q_set = set(group_keys[:val_target_groups])
    seen_train_q_hashes: set[str] = set()

    pref_candidates_val: list[When2CallCandidate] = []
    pref_candidates_train_by_mode: dict[str, list[When2CallCandidate]] = {m: [] for m in ACTION_MODES}

    for g_idx, nq in enumerate(group_keys):
        rows = pref_groups[nq]
        split_role = "val" if nq in val_q_set else "train"
        # Pick 1 clean representative per unique normalized question (prevent multi-copy overfit)
        row = rows[0]
        user_q = str(row["messages"][0]["content"]).strip()
        tools = normalize_tools_field(row.get("tools") or [])
        chosen_raw = str((row.get("chosen_response") or {}).get("content") or "")
        rej_raw = str((row.get("rejected_response") or {}).get("content") or "")
        chosen_mode = classify_when2call_response(chosen_raw)
        rej_mode = classify_when2call_response(rej_raw)
        if chosen_mode == rej_mode:
            continue

        synth = _synthesize_sibling_responses(tools, user_q, rng)
        synth[chosen_mode] = strip_toolcall_wrapper(chosen_raw)
        synth[rej_mode] = strip_toolcall_wrapper(rej_raw)

        q_hash = hashlib.sha256(nq.encode("utf-8")).hexdigest()[:16]
        seen_train_q_hashes.add(nq)
        cand = _assemble_candidate(
            row_id=f"w2c_pref:{q_hash}",
            family_id=f"w2c_pref:{q_hash}",
            source=f"nvidia/When2Call/train_pref/{chosen_mode}",
            workflow="when2call_decision",
            split_role=split_role,
            state={"tools": tools, "question": user_q},
            mode_texts=synth,
            gold_mode=chosen_mode,
            rng=rng,
        )
        if split_role == "val":
            if len(pref_candidates_val) < max_pref_val:
                pref_candidates_val.append(cand)
        else:
            pref_candidates_train_by_mode[chosen_mode].append(cand)

    # Select balanced train_pref rows across available modes
    pref_train: list[When2CallCandidate] = []
    for mode in ACTION_MODES:
        rng.shuffle(pref_candidates_train_by_mode[mode])
    if max_pref_train > 0:
        # Round-robin across non-empty modes up to max_pref_train
        idx_map = {m: 0 for m in ACTION_MODES}
        while len(pref_train) < max_pref_train:
            added_any = False
            for mode in ACTION_MODES:
                bucket = pref_candidates_train_by_mode[mode]
                i = idx_map[mode]
                if i < len(bucket):
                    pref_train.append(bucket[i])
                    idx_map[mode] += 1
                    added_any = True
                    if len(pref_train) >= max_pref_train:
                        break
            if not added_any:
                break

    # 2. Sample firewalled SFT rows (disjoint from val/pref questions) for extra direct/refusal/clarify balance
    sft_by_mode: dict[str, list[When2CallCandidate]] = {m: [] for m in ACTION_MODES}
    if max_sft_train > 0:
        with (snap / "train/when2call_train_sft.jsonl").open("r", encoding="utf-8") as f:
            sft_lines = [json.loads(l) for l in f if l.strip()]
        rng.shuffle(sft_lines)
        for row in sft_lines:
            stats["sft_total_read"] += 1
            msgs = row.get("messages") or []
            user_msgs = [m["content"] for m in msgs if m.get("role") == "user"]
            asst_msgs = [m["content"] for m in msgs if m.get("role") == "assistant"]
            if not user_msgs or not asst_msgs:
                continue
            user_q = str(user_msgs[-1]).strip()
            nq = _norm_question(user_q)
            if nq in seen_train_q_hashes or nq in val_q_set:
                continue
            blocked, _ = fw.is_blocked(user_q)
            if blocked:
                stats["firewall_blocked_sft"] += 1
                continue
            gold_raw = str(asst_msgs[-1]).strip()
            mode = classify_when2call_response(gold_raw)
            tools = normalize_tools_field(row.get("tools") or [])
            synth = _synthesize_sibling_responses(tools, user_q, rng)
            synth[mode] = strip_toolcall_wrapper(gold_raw)
            q_hash = hashlib.sha256(nq.encode("utf-8")).hexdigest()[:16]
            seen_train_q_hashes.add(nq)
            sft_by_mode[mode].append(
                _assemble_candidate(
                    row_id=f"w2c_sft:{q_hash}",
                    family_id=f"w2c_sft:{q_hash}",
                    source=f"nvidia/When2Call/train_sft/{mode}",
                    workflow="when2call_decision",
                    split_role="train",
                    state={"tools": tools, "question": user_q},
                    mode_texts=synth,
                    gold_mode=mode,
                    rng=rng,
                )
            )
            if sum(len(v) for v in sft_by_mode.values()) >= max_sft_train * 2:
                break

    sft_train: list[When2CallCandidate] = []
    idx_sft = {m: 0 for m in ACTION_MODES}
    while len(sft_train) < max_sft_train:
        added_any = False
        for mode in ACTION_MODES:
            b = sft_by_mode[mode]
            if idx_sft[mode] < len(b):
                sft_train.append(b[idx_sft[mode]])
                idx_sft[mode] += 1
                added_any = True
                if len(sft_train) >= max_sft_train:
                    break
        if not added_any:
            break

    # 3. Counterfactual 4-way minimal-edit families (also checked against test firewall!)
    raw_cf = generate_when2call_counterfactual_families(
        cf_families,
        val_families=cf_val_families,
        seed=seed,
    )
    cf_clean: list[When2CallCandidate] = []
    for c in raw_cf:
        blocked, _ = fw.is_blocked(str(c.state.get("question") or ""))
        if blocked:
            stats["firewall_blocked_cf"] += 1
            continue
        cf_clean.append(c)

    all_cands = pref_train + sft_train + pref_candidates_val + cf_clean
    mode_counts_train = Counter(c.gold_mode for c in all_cands if c.split_role == "train")
    mode_counts_val = Counter(c.gold_mode for c in all_cands if c.split_role == "val")
    stats.update(
        {
            "total_candidates": len(all_cands),
            "train_pref_count": len(pref_train),
            "train_sft_count": len(sft_train),
            "val_pref_count": len(pref_candidates_val),
            "cf_count": len(cf_clean),
            "train_mode_distribution": dict(mode_counts_train),
            "val_mode_distribution": dict(mode_counts_val),
        }
    )
    return all_cands, stats


@dataclass
class ScoredCandidateBundle:
    parquet_rows: list[dict[str, Any]]
    eval_summary: dict[str, Any]


def _blend_with_gold_anchor(
    probs: list[float],
    gold_idx: int,
    anchor_weight: float,
) -> list[float]:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return []
    one_hot = np.zeros_like(arr)
    one_hot[gold_idx] = 1.0
    blended = (1.0 - float(anchor_weight)) * arr + float(anchor_weight) * one_hot
    blended = np.maximum(blended, 0.0)
    tot = float(blended.sum())
    return (blended / tot).tolist() if tot > 0 else []


async def score_candidates_with_teachers_async(
    candidates: Sequence[When2CallCandidate],
    *,
    primary: _BaseDecisionTeacher,
    secondary: _BaseDecisionTeacher | None = None,
    secondary_fraction: float = 0.0,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 16,
    secondary_concurrency: int = 8,
    filter_choice_disagreement_on_gold: bool = False,
    gold_anchor_weight_on_disagree: float = 0.0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ScoredCandidateBundle:
    """
    Scores candidate decision bundles asynchronously with 1 or 2 native Decision teachers,
    applies Zero-Mass Quarantine, measures accuracy against verified gold labels, and
    returns `lean_start`-compatible Parquet dicts.
    """
    pool = MultiDecisionTeacherPool(
        primary=primary,
        secondary=secondary,
        secondary_weight=secondary_weight,
        blend_mode=blend_mode,
    )
    prim_sem = asyncio.Semaphore(max(1, int(primary_concurrency)))
    sec_sem = asyncio.Semaphore(max(1, int(secondary_concurrency)))

    total = len(candidates)
    done_cnt = 0

    async def _one(idx: int, cand: When2CallCandidate):
        nonlocal done_cnt
        use_sec = False
        if secondary is not None and secondary_fraction > 0.0:
            if secondary_fraction >= 1.0 or ((idx % 100) < int(round(secondary_fraction * 100))):
                use_sec = True
        try:
            pooled, raw_resps = await pool.score_item_async(
                cand.state,
                cand.questions,
                primary_sem=prim_sem,
                secondary_sem=sec_sem,
                use_secondary=use_sec,
            )
            err = None
        except Exception as exc:  # pragma: no cover - surfaced & counted cleanly
            pooled, raw_resps = {}, []
            err = f"{type(exc).__name__}: {exc}"
        done_cnt += 1
        if progress_callback and (done_cnt % 100 == 0 or done_cnt == total):
            progress_callback(done_cnt, total)
        return cand, pooled, raw_resps, err

    try:
        results = await asyncio.gather(*(_one(i, c) for i, c in enumerate(candidates)))
    finally:
        primary.close()
        if secondary is not None:
            secondary.close()

    parquet_rows: list[dict[str, Any]] = []
    errors = 0
    quarantined_items = 0
    filtered_disagreements = 0
    choice_gold_ok = 0
    choice_gold_total = 0
    mode_gold_ok = 0
    mode_gold_total = 0
    noul_gold_ok = 0
    noul_gold_total = 0
    dual_scored_q = 0
    dual_agree_q = 0
    jsd_vals: list[float] = []
    usage_by_teacher: dict[str, dict[str, float]] = {}

    for cand, pooled, raw_resps, err in results:
        for resp in raw_resps:
            u = usage_by_teacher.setdefault(
                resp.teacher_name,
                {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms_sum": 0.0},
            )
            u["requests"] += 1
            u["input_tokens"] += int(resp.usage.get("input_tokens") or 0)
            u["cached_tokens"] += int(resp.usage.get("cached_tokens") or 0)
            u["output_tokens"] += int(resp.usage.get("output_tokens") or 0)
            u["cost_usd"] += float(resp.estimated_cost_usd)
            u["latency_ms_sum"] += float(resp.latency_ms)

        if err is not None or not pooled:
            errors += 1
            quarantined_items += 1
            continue

        if not all(pooled.get(q.qid) and pooled[q.qid].eligible for q in cand.questions):
            quarantined_items += 1
            continue

        # Measure teacher agreement vs gold labels
        res_choice = pooled["response_choice"]
        res_mode = pooled["action_mode"]
        res_noul = pooled["should_call_tool"]

        for r in (res_choice, res_mode, res_noul):
            if len(r.teacher_answers) >= 2:
                dual_scored_q += 1
                if r.agreement:
                    dual_agree_q += 1
                jsd_vals.append(r.epistemic_jsd)

        gold_letter_idx = sorted(cand.options_map.keys()).index(cand.gold_letter)
        gold_mode_idx = ACTION_MODES.index(cand.gold_mode)
        gold_noul_idx = 1 if cand.gold_mode == "tool_call" else 0

        choice_probs = list(res_choice.probs)
        mode_probs = list(res_mode.probs)
        noul_probs = list(res_noul.probs)

        choice_match = int(np.argmax(choice_probs)) == gold_letter_idx
        mode_match = int(np.argmax(mode_probs)) == gold_mode_idx
        noul_match = int(np.argmax(noul_probs)) == gold_noul_idx

        choice_gold_total += 1
        choice_gold_ok += int(choice_match)
        mode_gold_total += 1
        mode_gold_ok += int(mode_match)
        noul_gold_total += 1
        noul_gold_ok += int(noul_match)

        # Optionally protect counterfactual/val or filter noisy teacher mismatches on train
        if cand.split_role == "train" and not choice_match:
            if filter_choice_disagreement_on_gold:
                filtered_disagreements += 1
                continue
            if gold_anchor_weight_on_disagree > 0.0:
                choice_probs = _blend_with_gold_anchor(choice_probs, gold_letter_idx, gold_anchor_weight_on_disagree)
        if cand.split_role == "train" and not mode_match and gold_anchor_weight_on_disagree > 0.0:
            mode_probs = _blend_with_gold_anchor(mode_probs, gold_mode_idx, gold_anchor_weight_on_disagree)
        if cand.split_role == "train" and not noul_match and gold_anchor_weight_on_disagree > 0.0:
            noul_probs = _blend_with_gold_anchor(noul_probs, gold_noul_idx, gold_anchor_weight_on_disagree)

        # Deterministic clean gold on held-out val rows so val panels verify ground truth
        if cand.split_role == "val":
            choice_probs = [1.0 if i == gold_letter_idx else 0.0 for i in range(4)]
            mode_probs = [1.0 if i == gold_mode_idx else 0.0 for i in range(4)]
            noul_probs = [1.0 if i == gold_noul_idx else 0.0 for i in range(2)]

        questions_dict: dict[str, Any] = {}
        for q in cand.questions:
            if q.kind == "choice":
                questions_dict[q.qid] = {
                    "type": "choice",
                    "instructions": q.prompt,
                    "criteria": {opt.id: opt.description for opt in q.options},
                }
            elif q.kind == "noul":
                questions_dict[q.qid] = {
                    "type": "noul",
                    "instructions": q.prompt,
                    "criteria": {opt.id: opt.description for opt in q.options},
                }

        gold_dict = {
            "response_choice": {
                "probabilities": {l: round(float(p), 6) for l, p in zip(sorted(cand.options_map.keys()), choice_probs)}
            },
            "action_mode": {
                "probabilities": {m: round(float(p), 6) for m, p in zip(ACTION_MODES, mode_probs)}
            },
            "should_call_tool": {
                "noul": round(float(noul_probs[1]), 6),
            },
        }

        parquet_rows.append(
            {
                "id": cand.row_id,
                "source_family": cand.family_id,
                "source": cand.source,
                "workflow": cand.workflow,
                "split_role": cand.split_role,
                "gold_mode": cand.gold_mode,
                "state": render_state_lean_start(cand.state),
                "questions": json.dumps(questions_dict, ensure_ascii=False),
                "gold": json.dumps(gold_dict, ensure_ascii=False),
            }
        )

    for _tname, u in usage_by_teacher.items():
        reqs = max(1, int(u["requests"]))
        u["mean_latency_ms"] = round(float(u["latency_ms_sum"]) / reqs, 2)
        del u["latency_ms_sum"]
        u["cost_usd"] = round(float(u["cost_usd"]), 5)

    summary = {
        "candidates_total": total,
        "admitted_rows": len(parquet_rows),
        "quarantined_or_error_items": quarantined_items,
        "http_or_parse_errors": errors,
        "filtered_disagreements": filtered_disagreements,
        "teacher_choice_gold_accuracy": round(choice_gold_ok / max(1, choice_gold_total), 4),
        "teacher_mode_gold_accuracy": round(mode_gold_ok / max(1, mode_gold_total), 4),
        "teacher_noul_gold_accuracy": round(noul_gold_ok / max(1, noul_gold_total), 4),
        "dual_teacher_questions": dual_scored_q,
        "dual_teacher_argmax_agreement": round(dual_agree_q / max(1, dual_scored_q), 4) if dual_scored_q else None,
        "dual_teacher_mean_jsd": round(float(sum(jsd_vals) / len(jsd_vals)), 5) if jsd_vals else None,
        "total_cost_usd": round(sum(u["cost_usd"] for u in usage_by_teacher.values()), 5),
        "usage_by_teacher": usage_by_teacher,
    }
    return ScoredCandidateBundle(parquet_rows=parquet_rows, eval_summary=summary)


def write_turn_parquet_pack(
    bundle: ScoredCandidateBundle,
    *,
    out_dir: str | Path,
    build_stats: Mapping[str, Any],
    teacher_mode: str,
) -> dict[str, Any]:
    """Writes split-locked Parquet files (`train`, `pref_val`, `cf_val`) + `turn_manifest.json`."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in bundle.parquet_rows if r["split_role"] == "train"]
    pref_val_rows = [
        r for r in bundle.parquet_rows if r["split_role"] == "val" and r["source_family"].startswith("w2c_pref:")
    ]
    cf_val_rows = [
        r for r in bundle.parquet_rows if r["split_role"] == "val" and r["source_family"].startswith("w2c_cf_")
    ]

    # Assert strict family non-crossing across train and val splits
    train_fams = {r["source_family"] for r in train_rows}
    val_fams = {r["source_family"] for r in pref_val_rows + cf_val_rows}
    overlap = train_fams & val_fams
    if overlap:
        raise RuntimeError(f"Split lock violation: {len(overlap)} families overlap between train and val.")

    schema_cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold")
    files_written: dict[str, dict[str, Any]] = {}

    def _dump(name: str, rows: list[dict[str, Any]]) -> None:
        fpath = out / name
        cols = {c: [r[c] for r in rows] for c in schema_cols}
        table = pa.table(cols)
        pq.write_table(table, str(fpath), compression="zstd")
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        files_written[name] = {
            "rows": len(rows),
            "decision_examples": len(rows) * 3,
            "bytes": fpath.stat().st_size,
            "sha256": digest,
            "mode_counts": dict(Counter(r["gold_mode"] for r in rows)),
        }

    _dump("when2call_train.parquet", train_rows)
    _dump("when2call_pref_val.parquet", pref_val_rows)
    _dump("when2call_cf_val.parquet", cf_val_rows)

    seal_hasher = hashlib.sha256()
    for name in sorted(files_written.keys()):
        seal_hasher.update(f"{name}:{files_written[name]['sha256']}\n".encode("utf-8"))
    manifest = {
        "turn_id": "flywheel_turn001_when2call",
        "target_benchmark": {"catalog_id": 62, "dataset": "When2Call MCQ"},
        "render_format": "lean_start",
        "teacher_mode": teacher_mode,
        "seal_sha256": seal_hasher.hexdigest(),
        "build_stats": dict(build_stats),
        "teacher_stats": dict(bundle.eval_summary),
        "files": files_written,
    }
    (out / "turn_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
