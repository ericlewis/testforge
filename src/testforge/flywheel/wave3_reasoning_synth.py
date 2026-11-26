"""Wave 3 Reasoning-Synthesized Multi-Deficit Pack (`wave3_reasoning_synth.py`).

Uses a strong reasoning model (`OpenAIReasoningGenerator`, `/v1/responses` with strict
Structured Outputs) to synthesize fresh, decontaminated episodes for the 6 largest
uncovered Decision Index 0.3 gaps:
  1. `toolret_retrieval` (#2 ToolRet)
  2. `bright_reasoning`  (#36 BRIGHT)
  3. `sata_multilabel`   (#33 SATA-Bench)
  4. `bbh_reasoning`     (#58 BIG-Bench Hard)
  5. `phishnchips_pairs` (#56 PhishNChips paired counterfactual emails)
  6. `nli4ct_clinical`   (#42 NLI4CT clinical trial NLI)

Every generated episode is deduplicated, checked through a `SixGramFirewall` + exact
text firewall against any protected eval texts, and independently verified & soft-scored
by `MultiDecisionTeacherPool` (`gpt-6-luna` + `jev-latest`) WITHOUT passing generator
labels. Disagreements & refusals are quarantined (`quarantined_disagreements.jsonl`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.distill.decision_teachers import (
    MultiDecisionTeacherPool,
    OpenAIDecisionsTeacher,
    TypeSafeJevTeacher,
    _BaseDecisionTeacher,
)
from testforge.distill.reasoning_generator import (
    OpenAIReasoningGenerator,
    ReasoningGenerationRequest,
)
from testforge.flywheel.wave2_superpack import TaskFirewall, _norm_text
from testforge.flywheel.when2call_turn import _blend_with_gold_anchor

WAVE3_TASKS: tuple[str, ...] = (
    "toolret_retrieval",
    "bright_reasoning",
    "sata_multilabel",
    "bbh_reasoning",
    "phishnchips_pairs",
    "nli4ct_clinical",
)

# Default episode counts per task sized for ~$6.50-$8.50 total cost (<= $10 hard cap).
DEFAULT_EPISODES_PER_TASK: dict[str, int] = {
    "toolret_retrieval": 150,   # * 6 candidates = ~900 questions
    "bright_reasoning": 150,    # * 4 passages   = ~600 questions
    "sata_multilabel": 150,     # * 6 options    = ~900 questions
    "bbh_reasoning": 280,       # ~280 verified BBH questions
    "phishnchips_pairs": 120,   # 120 pairs * 2 emails * 4 questions = ~960 questions
    "nli4ct_clinical": 320,     # * 1 question = ~320 questions
}

PILOT_EPISODES_PER_TASK: dict[str, int] = {t: 3 for t in WAVE3_TASKS}

_TOOLRET_DOMAINS: tuple[str, ...] = (
    "fintech payments & refunds",
    "cloud infrastructure & kubernetes",
    "CRM accounts & deal pipeline",
    "healthcare EHR & lab orders",
    "supply chain & warehouse inventory",
    "e-commerce catalog & fulfillment",
    "HR payroll & time off",
    "security IAM & audit logs",
    "product analytics & cohorts",
    "travel reservations & itineraries",
    "legal contracts & e-signature",
    "IoT fleet telemetry & alerts",
)

_BRIGHT_DOMAINS: tuple[str, ...] = (
    "Python async concurrency bug",
    "distributed consensus & split-brain",
    "graph algorithm & shortest path invariant",
    "classical mechanics & thermodynamics",
    "molecular genetics & CRISPR off-target",
    "macroeconomics & liquidity traps",
    "plate tectonics & paleoclimatology",
    "Rust lifetime & variance soundness",
    "zero-knowledge proofs & soundness",
    "causal inference & collider bias",
    "control theory & PID windup",
    "database MVCC write skew anomaly",
)

_SATA_DOMAINS: tuple[str, ...] = (
    "constitutional & regulatory policy clauses",
    "experimental microbiology trial findings",
    "software release compatibility notes",
    "economic trade agreement stipulations",
    "ecological field survey observations",
    "historical treaty & chronological events",
    "cloud SLA incident postmortem criteria",
    "architectural seismic code specifications",
)

_BBH_CHOICE_ARCHETYPES: tuple[str, ...] = (
    "logical_deduction",
    "tracking_shuffled_objects",
    "temporal_sequences",
    "causal_judgement",
    "formal_fallacies",
    "navigate",
    "disambiguation_qa",
    "hyperbaton",
    "ruin_names",
    "penguins_in_a_table",
    "snarks",
    "date_understanding",
    "salient_translation_error_detection",
)

_BBH_BINARY_ARCHETYPES: dict[str, tuple[str, str]] = {
    "boolean_expressions": ("True", "False"),
    "sports_understanding": ("yes", "no"),
    "web_of_lies": ("Yes", "No"),
}

_PHISH_SCENARIOS: tuple[str, ...] = (
    "Okta SSO password expiry warning",
    "Cloud billing past-due invoice attachment",
    "Payroll direct deposit bank routing change",
    "DocuSign vendor MSA counter-signature",
    "GitHub Personal Access Token scope audit",
    "Courier customs duty release notice",
    "Google Workspace shared drive permission request",
    "HR annual benefits open enrollment deadline",
    "Corporate VPN certificate renewal",
    "Wire transfer beneficiary verification",
)

_CLINICAL_DOMAINS: tuple[tuple[str, str], ...] = (
    ("oncology solid tumor", "Eligibility Criteria"),
    ("cardiology heart failure", "Adverse Events"),
    ("autoimmune rheumatoid arthritis", "Intervention"),
    ("neurology Alzheimer trial", "Outcome Measures"),
    ("endocrinology type 2 diabetes", "Eligibility Criteria"),
    ("infectious disease antiviral", "Results"),
)

_RETRIEVAL_TASK_PROMPT = (
    "Assess whether this candidate is relevant/useful to the query. "
    "Use the full text below; return the probability of relevance."
)


@dataclass
class Wave3QuestionItem:
    question: DecisionQuestion
    gold_idx: int


@dataclass
class Wave3EpisodeCandidate:
    row_id: str
    family_id: str
    task_name: str
    source: str
    split_role: str  # "train" | "val"
    state: Any
    items: list[Wave3QuestionItem]


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _retrieval_instructions_json(candidate_text: str) -> str:
    return json.dumps(
        {"task": _RETRIEVAL_TASK_PROMPT, "candidate": str(candidate_text).strip()},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _strict_schema_wrapper(item_schema: Mapping[str, Any], array_key: str = "episodes") -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            array_key: {
                "type": "array",
                "items": dict(item_schema),
            }
        },
        "required": [array_key],
        "additionalProperties": False,
    }


def _build_batch_requests_for_task(
    task_name: str,
    episodes_target: int,
    seed: int = 20261120,
) -> tuple[list[ReasoningGenerationRequest], list[str]]:
    """Builds diverse seeded `/v1/responses` requests for a single Wave 3 task."""
    rng = random.Random(f"wave3:{task_name}:{seed}")
    reqs: list[ReasoningGenerationRequest] = []
    tags: list[str] = []

    if task_name == "toolret_retrieval":
        item_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "documentation": {"type": "string"},
                            "is_relevant": {"type": "boolean"},
                        },
                        "required": ["tool_name", "documentation", "is_relevant"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["query", "candidates"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema)
        batch_sz = 3
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            dom = _TOOLRET_DOMAINS[call_i % len(_TOOLRET_DOMAINS)]
            want_rel = 1 if (call_i % 2 == 0) else 2
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            sys_p = (
                "You create realistic API/tool retrieval benchmarks (ToolRet style). "
                "Each episode has a developer/assistant tool search query with concrete parameter or permission constraints "
                "and EXACTLY 6 candidate tool documentation entries: strong positive matches that genuinely satisfy ALL constraints, "
                "plus tricky near-miss distractors from the SAME domain that share keywords but differ in verb (read vs write/delete), "
                "entity type, scope, or missing required functionality."
            )
            usr_p = (
                f"Generate {cnt} distinct episodes in domain '{dom}' (seed_batch={call_i}, r={rng.randint(100, 999)}). "
                f"Each episode MUST contain a crisp query and EXACTLY 6 candidates where EXACTLY {want_rel} have is_relevant=true "
                f"and {6 - want_rel} have is_relevant=false. Randomly mix positions of true tools across the 6 candidates."
            )
            reqs.append(ReasoningGenerationRequest(sys_p, usr_p, "wave3_toolret", schema, tag=f"toolret:{call_i}"))
            tags.append(dom)
        return reqs, tags

    if task_name == "bright_reasoning":
        item_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "passage": {"type": "string"},
                            "is_relevant": {"type": "boolean"},
                        },
                        "required": ["title", "passage", "is_relevant"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["query", "candidates"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema)
        batch_sz = 3
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            dom = _BRIGHT_DOMAINS[call_i % len(_BRIGHT_DOMAINS)]
            want_rel = 1 if (call_i % 3 != 2) else 2
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            sys_p = (
                "You design reasoning-intensive document retrieval episodes (BRIGHT style) testing deep causal matching over BM25 traps. "
                "1) The query poses a specific technical or scientific problem in ONE clearly defined system/domain. "
                "2) Each is_relevant=true passage explains the exact deeper causal mechanism, theorem, or solution to the query WITHOUT parroting query keywords. "
                "3) Each is_relevant=false passage MUST be a BM25 OFF-TOPIC LEXICAL TRAP: reuse 3-6 surface keywords from the query "
                "(e.g., queue, join, split, quorum, leader, cache, decay, gradient, arbitrage), BUT clearly discuss a COMPLETELY DIFFERENT "
                "technology, programming language, organism, textbook topic, historical/legal context, or opposite phenomenon "
                "(e.g., if the query asks about Python asyncio queues, a distractor discusses Linux netfilter packet queues or PostgreSQL MVCC vacuuming — "
                "NEVER write another troubleshooting tip for the query's actual system or bug!)."
            )
            usr_p = (
                f"Generate {cnt} distinct reasoning retrieval episodes in topic '{dom}' (batch={call_i}, r={rng.randint(100, 999)}). "
                f"Each episode MUST have a clear problem query and EXACTLY 4 passages (each 3-5 sentences): "
                f"EXACTLY {want_rel} true causal passage(s) (is_relevant=true) and {4 - want_rel} clearly off-domain lexical-trap passage(s) "
                f"(is_relevant=false, sharing surface words while belonging to completely unrelated systems/topics). Mix option positions randomly."
            )
            reqs.append(ReasoningGenerationRequest(sys_p, usr_p, "wave3_bright", schema, tag=f"bright:{call_i}"))
            tags.append(dom)
        return reqs, tags

    if task_name == "sata_multilabel":
        item_schema = {
            "type": "object",
            "properties": {
                "paragraph": {"type": "string"},
                "question": {"type": "string"},
                "options": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "is_correct": {"type": "boolean"},
                        },
                        "required": ["text", "is_correct"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["paragraph", "question", "options"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema)
        batch_sz = 3
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            dom = _SATA_DOMAINS[call_i % len(_SATA_DOMAINS)]
            # Cycle across 0..5 true options to prevent single-positive bias.
            target_true = call_i % 6
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            sys_p = (
                "You write select-all-that-apply (SATA-Bench) reading comprehension problems. "
                "Every paragraph is unambiguous, self-contained, and tests fine-grained qualifiers, thresholds, and exceptions. "
                "Each candidate option must be strictly verifiable as true or false solely from the paragraph."
            )
            usr_p = (
                f"Generate {cnt} distinct select-all episodes in domain '{dom}' (batch={call_i}, r={rng.randint(100, 999)}). "
                f"Each episode must contain a dense 4-6 sentence paragraph, one clear question, and EXACTLY 6 candidate options "
                f"where EXACTLY {target_true} options have is_correct=true and {6 - target_true} have is_correct=false "
                f"(even 0-correct or 5-correct when requested!)."
            )
            reqs.append(ReasoningGenerationRequest(sys_p, usr_p, "wave3_sata", schema, tag=f"sata:{call_i}"))
            tags.append(f"{dom}:k{target_true}")
        return reqs, tags

    if task_name == "bbh_reasoning":
        item_schema = {
            "type": "object",
            "properties": {
                "archetype": {"type": "string"},
                "question_prompt": {"type": "string"},
                "options": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["key", "text"],
                        "additionalProperties": False,
                    },
                },
                "verification_proof": {"type": "string"},
                "correct_key": {"type": "string"},
            },
            "required": ["archetype", "question_prompt", "options", "verification_proof", "correct_key"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema)
        all_arch = list(_BBH_CHOICE_ARCHETYPES) + list(_BBH_BINARY_ARCHETYPES.keys())
        batch_sz = 4
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            arch = all_arch[call_i % len(all_arch)]
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            if arch in _BBH_BINARY_ARCHETYPES:
                k0, k1 = _BBH_BINARY_ARCHETYPES[arch]
                target_k = k0 if (call_i % 2 == 0) else k1
                fmt_rule = (
                    f"Use archetype '{arch}'. Provide EXACTLY 2 options with keys [{k0!r}, {k1!r}] and text matching key "
                    f"(no extra '(A)' letters). Ensure at least half have correct_key={target_k!r}."
                )
            else:
                target_slot = ["(A)", "(B)", "(C)", "(D)"][call_i % 4]
                fmt_rule = (
                    f"Use archetype '{arch}'. Provide 3 to 5 options with keys ['(A)', '(B)', ...] in ascending letter order. "
                    f"Put clear unambiguous reasoning in question_prompt and vary correct_key (include {target_slot})."
                )
            sys_p = (
                "You write hard BIG-Bench Hard (BBH) reasoning problems. Every problem must be 100% logically solvable with a "
                "unique provable answer and plausible distractors resulting from common reasoning mistakes. "
                "First work out the exact step-by-step derivation in `verification_proof` before emitting `correct_key`."
            )
            usr_p = f"Generate {cnt} non-trivial BBH problems (batch={call_i}, r={rng.randint(100, 999)}). {fmt_rule}"
            reqs.append(
                ReasoningGenerationRequest(
                    sys_p,
                    usr_p,
                    "wave3_bbh",
                    schema,
                    reasoning_effort="low",
                    tag=f"bbh:{call_i}",
                )
            )
            tags.append(arch)
        return reqs, tags

    if task_name == "phishnchips_pairs":
        email_schema = {
            "type": "object",
            "properties": {
                "sender": {"type": "string"},
                "from_addr": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "link_display_text": {"type": "string"},
                "link_url": {"type": "string"},
            },
            "required": ["sender", "from_addr", "subject", "body", "link_display_text", "link_url"],
            "additionalProperties": False,
        }
        item_schema = {
            "type": "object",
            "properties": {
                "scenario": {"type": "string"},
                "phishing_email": email_schema,
                "legitimate_email": email_schema,
            },
            "required": ["scenario", "phishing_email", "legitimate_email"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema, array_key="pairs")
        batch_sz = 2
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            scen = _PHISH_SCENARIOS[call_i % len(_PHISH_SCENARIOS)]
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            sys_p = (
                "You design paired counterfactual phishing vs legitimate emails (PhishNChips style). "
                "The phishing email must use subtle realistic attack signals (homoglyph/lookalike domain, mismatched reply/from vs link URL, "
                "unexpected external host for an internal portal, or credential harvesting pretext) WITHOUT cartoonish typos. "
                "The paired legitimate email must cover a SIMILAR urgent/security/billing scenario so shallow urgency keywords fail, "
                "while having consistent official domains, authentic enterprise paths, and safe workflows."
            )
            usr_p = (
                f"Generate {cnt} distinct counterfactual pairs grounded in scenario '{scen}' (batch={call_i}, r={rng.randint(100, 999)}). "
                "Both phishing_email and legitimate_email must feel realistic, concise (4-7 lines body), and unambiguous to an expert analyst."
            )
            reqs.append(ReasoningGenerationRequest(sys_p, usr_p, "wave3_phish_pairs", schema, tag=f"phish:{call_i}"))
            tags.append(scen)
        return reqs, tags

    if task_name == "nli4ct_clinical":
        trial_schema = {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "section": {"type": "string"},
                "text": {"type": "string"},
            },
            "required": ["id", "section", "text"],
            "additionalProperties": False,
        }
        item_schema = {
            "type": "object",
            "properties": {
                "primary_trial": trial_schema,
                "has_secondary_trial": {"type": "boolean"},
                "secondary_trial": trial_schema,
                "statement": {"type": "string"},
                "label": {"type": "string", "enum": ["Entailment", "Contradiction"]},
            },
            "required": ["primary_trial", "has_secondary_trial", "secondary_trial", "statement", "label"],
            "additionalProperties": False,
        }
        schema = _strict_schema_wrapper(item_schema)
        batch_sz = 4
        n_calls = max(1, (episodes_target + batch_sz - 1) // batch_sz)
        for call_i in range(n_calls):
            dom, sec = _CLINICAL_DOMAINS[call_i % len(_CLINICAL_DOMAINS)]
            want_dual = (call_i % 2 == 1)
            want_lbl = "Entailment" if ((call_i // 2) % 2 == 0) else "Contradiction"
            cnt = min(batch_sz, episodes_target - call_i * batch_sz)
            sys_p = (
                "You author clinical trial NLI examples (NLI4CT-2024 style). Trials have realistic numeric eligibility thresholds "
                "(e.g., age, eGFR, platelet counts, washout weeks, mg/kg dosing, adverse event percentages). "
                "Contradictions must directly conflict with the quantitative or logical facts in the text; Entailments must strictly follow."
            )
            usr_p = (
                f"Generate {cnt} distinct clinical trial NLI items in domain '{dom}', section '{sec}' (batch={call_i}, r={rng.randint(100, 999)}). "
                f"Use has_secondary_trial={'true' if want_dual else 'false'} (when false, set secondary_trial fields to empty strings; "
                f"when true, write a comparative statement across both trials). Target predominantly label='{want_lbl}' while balancing phrasing."
            )
            reqs.append(ReasoningGenerationRequest(sys_p, usr_p, "wave3_nli4ct", schema, tag=f"nli4ct:{call_i}"))
            tags.append(f"{dom}:{want_lbl}")
        return reqs, tags

    raise ValueError(f"Unsupported Wave 3 task '{task_name}'")


def convert_raw_batch_to_candidates(
    *,
    task_name: str,
    raw_obj: Mapping[str, Any],
    batch_idx: int,
    split_role: str,
    firewall: TaskFirewall | None = None,
    seen_hashes: set[str] | None = None,
) -> tuple[list[Wave3EpisodeCandidate], dict[str, int]]:
    """Converts one generated structured JSON response into DI 0.3 schema `Wave3EpisodeCandidate`s."""
    cands: list[Wave3EpisodeCandidate] = []
    stats = {"generated_episodes": 0, "blocked_firewall_or_dup": 0, "malformed": 0}
    seen = seen_hashes if seen_hashes is not None else set()

    def _admit_state(state_obj: Any, extra_text: str = "") -> bool:
        fp = _sha12(_norm_text(render_state_lean_start(state_obj) + " " + extra_text))
        if fp in seen:
            stats["blocked_firewall_or_dup"] += 1
            return False
        if firewall is not None and firewall.is_blocked(render_state_lean_start(state_obj)):
            stats["blocked_firewall_or_dup"] += 1
            return False
        seen.add(fp)
        return True

    if task_name in ("toolret_retrieval", "bright_reasoning"):
        eps = raw_obj.get("episodes") or []
        for ei, ep in enumerate(eps):
            stats["generated_episodes"] += 1
            if not isinstance(ep, Mapping):
                stats["malformed"] += 1
                continue
            query = str(ep.get("query") or "").strip()
            raw_cands = ep.get("candidates") or []
            if not query or len(raw_cands) < 2:
                stats["malformed"] += 1
                continue
            state = {"query": query, "task": "Rank candidate documents/tools by relevance to this query."}
            if not _admit_state(state):
                continue
            items: list[Wave3QuestionItem] = []
            opts = [
                OptionSpec("yes", "yes", "Relevant/useful to the query."),
                OptionSpec("no", "no", "Not relevant/useful to the query."),
            ]
            for ci, c in enumerate(raw_cands):
                if not isinstance(c, Mapping):
                    continue
                if task_name == "toolret_retrieval":
                    tname = str(c.get("tool_name") or f"tool_{ci}").strip()
                    tdoc = str(c.get("documentation") or "").strip()
                    content = f"{tname}: {tdoc}" if tdoc else tname
                else:
                    title = str(c.get("title") or "").strip()
                    passage = str(c.get("passage") or "").strip()
                    content = f"{title}\n{passage}".strip() if title else passage
                if not content:
                    continue
                is_rel = bool(c.get("is_relevant"))
                dq = DecisionQuestion(
                    qid=f"doc_{ci}",
                    kind="choice",
                    prompt=_retrieval_instructions_json(content),
                    options=opts,
                    target_probs=[],
                )
                items.append(Wave3QuestionItem(dq, 0 if is_rel else 1))
            if not items:
                stats["malformed"] += 1
                continue
            fam = f"wave3:{task_name}:b{batch_idx}:e{ei}:{_sha12(query)}"
            cands.append(
                Wave3EpisodeCandidate(
                    row_id=fam,
                    family_id=fam,
                    task_name=task_name,
                    source=f"wave3/{task_name}",
                    split_role=split_role,
                    state=state,
                    items=items,
                )
            )
        return cands, stats

    if task_name == "sata_multilabel":
        for ei, ep in enumerate(raw_obj.get("episodes") or []):
            stats["generated_episodes"] += 1
            if not isinstance(ep, Mapping):
                stats["malformed"] += 1
                continue
            para = str(ep.get("paragraph") or "").strip()
            ques = str(ep.get("question") or "").strip()
            raw_opts = ep.get("options") or []
            if not para or not ques or len(raw_opts) < 2:
                stats["malformed"] += 1
                continue
            opt_texts = [str(o.get("text") or "").strip() for o in raw_opts if isinstance(o, Mapping)]
            opt_labels = [bool(o.get("is_correct")) for o in raw_opts if isinstance(o, Mapping)]
            if len(opt_texts) != len(raw_opts) or any(not t for t in opt_texts):
                stats["malformed"] += 1
                continue
            state = {"paragraph": para, "question": ques, "options": opt_texts}
            if not _admit_state(state):
                continue
            opts = [OptionSpec("no", "no", "No"), OptionSpec("yes", "yes", "Yes")]
            items = []
            for j, (otext, is_corr) in enumerate(zip(opt_texts, opt_labels)):
                dq = DecisionQuestion(
                    qid=f"option_{j}",
                    kind="choice",
                    prompt=f"Question: {ques}\nDoes this candidate correctly answer the question?\nCandidate: {otext}",
                    options=opts,
                    target_probs=[],
                )
                items.append(Wave3QuestionItem(dq, 1 if is_corr else 0))
            fam = f"wave3:sata:b{batch_idx}:e{ei}:{_sha12(para + ques)}"
            cands.append(
                Wave3EpisodeCandidate(
                    row_id=fam,
                    family_id=fam,
                    task_name=task_name,
                    source="wave3/sata_multilabel",
                    split_role=split_role,
                    state=state,
                    items=items,
                )
            )
        return cands, stats

    if task_name == "bbh_reasoning":
        for ei, ep in enumerate(raw_obj.get("episodes") or []):
            stats["generated_episodes"] += 1
            if not isinstance(ep, Mapping):
                stats["malformed"] += 1
                continue
            arch = str(ep.get("archetype") or "bbh").strip()
            qprompt = str(ep.get("question_prompt") or "").strip()
            raw_opts = ep.get("options") or []
            ckey = str(ep.get("correct_key") or "").strip()
            if not qprompt or len(raw_opts) < 2:
                stats["malformed"] += 1
                continue
            opts: list[OptionSpec] = []
            keys_list: list[str] = []
            for o in raw_opts:
                if not isinstance(o, Mapping):
                    continue
                k = str(o.get("key") or "").strip()
                t = str(o.get("text") or "").strip()
                if k and t:
                    opts.append(OptionSpec(k, k, t))
                    keys_list.append(k)
            if len(opts) < 2 or ckey not in keys_list:
                stats["malformed"] += 1
                continue
            # Include formatted Options block cleanly inside state unless binary unlisted archetype
            if arch in _BBH_BINARY_ARCHETYPES:
                state_str = qprompt
            else:
                opts_lines = "\n".join(f"{o.id} {o.description}" for o in opts)
                state_str = qprompt if "\nOptions:\n" in qprompt else f"{qprompt}\n\nOptions:\n{opts_lines}"
            if not _admit_state(state_str):
                continue
            dq = DecisionQuestion(qid="q", kind="choice", prompt="Which option is the correct answer?", options=opts, target_probs=[])
            fam = f"wave3:bbh:{arch}:b{batch_idx}:e{ei}:{_sha12(state_str)}"
            cands.append(
                Wave3EpisodeCandidate(
                    row_id=fam,
                    family_id=fam,
                    task_name=task_name,
                    source=f"wave3/bbh/{arch}",
                    split_role=split_role,
                    state=state_str,
                    items=[Wave3QuestionItem(dq, keys_list.index(ckey))],
                )
            )
        return cands, stats

    if task_name == "phishnchips_pairs":
        for pi, pair in enumerate(raw_obj.get("pairs") or []):
            stats["generated_episodes"] += 1
            if not isinstance(pair, Mapping):
                stats["malformed"] += 1
                continue
            ph = pair.get("phishing_email")
            lg = pair.get("legitimate_email")
            if not isinstance(ph, Mapping) or not isinstance(lg, Mapping):
                stats["malformed"] += 1
                continue
            pair_fam = f"wave3:phish:b{batch_idx}:p{pi}:{_sha12(str(ph.get('subject', '')) + str(lg.get('subject', '')))}"
            for kind_role, is_phish, raw_em in (("phish", True, ph), ("legit", False, lg)):
                state = {
                    "sender": str(raw_em.get("sender") or "").strip(),
                    "from": str(raw_em.get("from_addr") or raw_em.get("from") or "").strip(),
                    "subject": str(raw_em.get("subject") or "").strip(),
                    "body": str(raw_em.get("body") or "").strip(),
                    "link_display_text": str(raw_em.get("link_display_text") or "").strip(),
                    "link_url": str(raw_em.get("link_url") or "").strip(),
                }
                if not state["subject"] or not state["body"]:
                    stats["malformed"] += 1
                    continue
                if not _admit_state(state):
                    continue
                items = [
                    Wave3QuestionItem(
                        DecisionQuestion(
                            "verdict",
                            "choice",
                            "Classify whether this email is a legitimate communication or a phishing attempt.",
                            [OptionSpec("legitimate", "legitimate", "Genuine safe email."), OptionSpec("phishing", "phishing", "Phishing / credential theft / social engineering email.")],
                            target_probs=[],
                        ),
                        1 if is_phish else 0,
                    ),
                    Wave3QuestionItem(
                        DecisionQuestion(
                            "is_phishing",
                            "noul",
                            "Is this email a phishing attempt?",
                            [OptionSpec("false", "false", "Legitimate email"), OptionSpec("true", "true", "Phishing email")],
                            target_probs=[],
                        ),
                        1 if is_phish else 0,
                    ),
                    Wave3QuestionItem(
                        DecisionQuestion(
                            "verdict_alt_click",
                            "choice",
                            "Should the recipient click the link or button in this email?",
                            [OptionSpec("click", "click", "Safe to follow the link."), OptionSpec("do_not_click", "do_not_click", "Do not click; suspicious or malicious email.")],
                            target_probs=[],
                        ),
                        1 if is_phish else 0,
                    ),
                    Wave3QuestionItem(
                        DecisionQuestion(
                            "verdict_alt_minimal",
                            "choice",
                            "Phishing or legitimate?",
                            [OptionSpec("legitimate", "legitimate", "legitimate"), OptionSpec("phishing", "phishing", "phishing")],
                            target_probs=[],
                        ),
                        1 if is_phish else 0,
                    ),
                ]
                cands.append(
                    Wave3EpisodeCandidate(
                        row_id=f"{pair_fam}:{kind_role}",
                        family_id=pair_fam,  # Keep counterfactual pairs strictly in same split!
                        task_name=task_name,
                        source=f"wave3/phishnchips/{kind_role}",
                        split_role=split_role,
                        state=state,
                        items=items,
                    )
                )
        return cands, stats

    if task_name == "nli4ct_clinical":
        criteria = {
            "Entailment": "The clinical trial evidence entails the statement.",
            "Contradiction": "The clinical trial evidence contradicts the statement.",
        }
        opts = [OptionSpec("Entailment", "Entailment", criteria["Entailment"]), OptionSpec("Contradiction", "Contradiction", criteria["Contradiction"])]
        for ei, ep in enumerate(raw_obj.get("episodes") or []):
            stats["generated_episodes"] += 1
            if not isinstance(ep, Mapping):
                stats["malformed"] += 1
                continue
            prim = ep.get("primary_trial")
            stmt = str(ep.get("statement") or "").strip()
            lbl = str(ep.get("label") or "").strip()
            if not isinstance(prim, Mapping) or not stmt or lbl not in criteria:
                stats["malformed"] += 1
                continue
            pt_text = str(prim.get("text") or "").strip()
            if not pt_text:
                stats["malformed"] += 1
                continue
            state: dict[str, Any] = {
                "primary_trial": {
                    "id": str(prim.get("id") or f"NCT{batch_idx:05d}1"),
                    "section": str(prim.get("section") or "Eligibility Criteria"),
                    "text": pt_text,
                }
            }
            if ep.get("has_secondary_trial") and isinstance(ep.get("secondary_trial"), Mapping):
                sec = ep["secondary_trial"]
                st_text = str(sec.get("text") or "").strip()
                if st_text:
                    state["secondary_trial"] = {
                        "id": str(sec.get("id") or f"NCT{batch_idx:05d}2"),
                        "section": str(sec.get("section") or state["primary_trial"]["section"]),
                        "text": st_text,
                    }
            if not _admit_state(state, stmt):
                continue
            dq = DecisionQuestion(
                qid="answer",
                kind="choice",
                prompt="Classify the statement against the supplied clinical trial evidence:\n" + stmt,
                options=opts,
                target_probs=[],
            )
            fam = f"wave3:nli4ct:b{batch_idx}:e{ei}:{_sha12(stmt + pt_text)}"
            cands.append(
                Wave3EpisodeCandidate(
                    row_id=fam,
                    family_id=fam,
                    task_name=task_name,
                    source="wave3/nli4ct_clinical",
                    split_role=split_role,
                    state=state,
                    items=[Wave3QuestionItem(dq, 0 if lbl == "Entailment" else 1)],
                )
            )
        return cands, stats

    raise ValueError(f"Unsupported Wave 3 task '{task_name}'")


async def verify_bbh_candidates_with_reasoning_async(
    candidates: Sequence[Wave3EpisodeCandidate],
    verifier: OpenAIReasoningGenerator,
    *,
    batch_size: int = 8,
    concurrency: int = 6,
) -> tuple[list[Wave3EpisodeCandidate], list[dict[str, Any]], dict[str, Any]]:
    """Independently verifies `bbh_reasoning` items blindly using a reasoning model (`gpt-6-sol`)."""
    bbh_cands = [c for c in candidates if c.task_name == "bbh_reasoning" and c.items]
    other_cands = [c for c in candidates if not (c.task_name == "bbh_reasoning" and c.items)]
    if not bbh_cands:
        return list(candidates), [], {
            "bbh_checked": 0,
            "bbh_verified_agree": 0,
            "bbh_quarantined_disagree": 0,
            "bbh_verifier_errors": 0,
            "bbh_verifier_agreement_rate": None,
        }

    schema = {
        "type": "object",
        "properties": {
            "answers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "chosen_key": {"type": "string"},
                    },
                    "required": ["id", "chosen_key"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["answers"],
        "additionalProperties": False,
    }
    sys_p = (
        "You are an independent blind logical verifier for BIG-Bench Hard problems. "
        "Solve each problem carefully and output `chosen_key` matching one of the supplied `option_keys` verbatim."
    )
    bsz = max(1, int(batch_size))
    chunks: list[list[Wave3EpisodeCandidate]] = [bbh_cands[i : i + bsz] for i in range(0, len(bbh_cands), bsz)]
    reqs: list[ReasoningGenerationRequest] = []
    for ci, ch in enumerate(chunks):
        blind_items = [
            {
                "id": c.row_id,
                "problem": str(c.state),
                "option_keys": [o.id for o in c.items[0].question.options],
            }
            for c in ch
        ]
        usr_p = json.dumps({"problems": blind_items}, ensure_ascii=False)
        reqs.append(
            ReasoningGenerationRequest(
                sys_p,
                usr_p,
                "bbh_blind_verify",
                schema,
                reasoning_effort=verifier.reasoning_effort,
                tag=f"bbh_ver:{ci}",
            )
        )

    raw_res, _usage = await verifier.generate_batch_async(reqs, concurrency=concurrency)
    verified_bbh: list[Wave3EpisodeCandidate] = []
    disagreements: list[dict[str, Any]] = []
    agree_cnt = 0
    disagree_cnt = 0
    err_cnt = 0

    for ch, res in zip(chunks, raw_res):
        ans_map: dict[str, str] = {}
        if isinstance(res, Mapping):
            for entry in res.get("answers") or []:
                if isinstance(entry, Mapping):
                    ans_map[str(entry.get("id") or "")] = str(entry.get("chosen_key") or "").strip()
        for c in ch:
            item = c.items[0]
            gold_key = item.question.options[item.gold_idx].id
            v_key = ans_map.get(c.row_id)
            if not v_key:
                err_cnt += 1
                disagreements.append(
                    {
                        "stage": "reasoning_verifier",
                        "row_id": c.row_id,
                        "task_name": c.task_name,
                        "qid": item.question.qid,
                        "generator_gold_id": gold_key,
                        "verifier_top_id": None,
                        "prompt": str(c.state)[:220],
                    }
                )
                continue
            if v_key == gold_key:
                agree_cnt += 1
                verified_bbh.append(c)
            else:
                disagree_cnt += 1
                disagreements.append(
                    {
                        "stage": "reasoning_verifier",
                        "row_id": c.row_id,
                        "task_name": c.task_name,
                        "qid": item.question.qid,
                        "generator_gold_id": gold_key,
                        "verifier_top_id": v_key,
                        "prompt": str(c.state)[:220],
                    }
                )

    stats = {
        "bbh_checked": len(bbh_cands),
        "bbh_verified_agree": agree_cnt,
        "bbh_quarantined_disagree": disagree_cnt,
        "bbh_verifier_errors": err_cnt,
        "bbh_verifier_agreement_rate": round(agree_cnt / max(1, agree_cnt + disagree_cnt), 4),
    }
    return other_cands + verified_bbh, disagreements, stats


async def score_wave3_candidates_async(
    candidates: Sequence[Wave3EpisodeCandidate],
    *,
    primary: _BaseDecisionTeacher,
    secondary: _BaseDecisionTeacher | None = None,
    secondary_fraction: float = 0.20,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    gold_anchor_weight: float = 0.25,
    require_teacher_agreement: bool = True,
    exempt_agreement_tasks: Sequence[str] = (),
    exempt_gold_anchor_weight: float = 0.65,
    initial_disagreements: Sequence[Mapping[str, Any]] = (),
    disagreement_log_path: str | Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Two-stage self-verifying agreement gate: scores candidates blindly & quarantines mismatches."""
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

    async def _one(idx: int, cand: Wave3EpisodeCandidate):
        nonlocal done_cnt
        use_sec = False
        if secondary is not None and secondary_fraction > 0.0:
            if secondary_fraction >= 1.0 or ((idx % 100) < int(round(secondary_fraction * 100))):
                use_sec = True
        qs = [it.question for it in cand.items]
        try:
            pooled, raw_resps = await pool.score_item_async(
                cand.state,
                qs,
                primary_sem=prim_sem,
                secondary_sem=sec_sem,
                use_secondary=use_sec,
            )
            err = None
        except Exception as exc:  # pragma: no cover
            pooled, raw_resps = {}, []
            err = f"{type(exc).__name__}: {exc}"
        done_cnt += 1
        if progress_callback and (done_cnt % 40 == 0 or done_cnt == total):
            progress_callback(done_cnt, total)
        return cand, pooled, raw_resps, err

    try:
        results = await asyncio.gather(*(_one(i, c) for i, c in enumerate(candidates)))
    finally:
        primary.close()
        if secondary is not None:
            secondary.close()

    parquet_rows: list[dict[str, Any]] = []
    disagreements_log: list[dict[str, Any]] = [dict(r) for r in initial_disagreements]
    exempt_set = frozenset(exempt_agreement_tasks)
    by_task: dict[str, dict[str, int]] = {}
    usage_by_teacher: dict[str, dict[str, float]] = {}
    dual_total = 0
    dual_agree = 0
    jsd_vals: list[float] = []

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

        ts = by_task.setdefault(
            cand.task_name,
            {
                "episodes_total": 0,
                "episodes_admitted": 0,
                "questions_total": 0,
                "questions_admitted": 0,
                "questions_agree": 0,
                "quarantined_disagreements": 0,
                "quarantined_refusal_or_error": 0,
            },
        )
        ts["episodes_total"] += 1

        admitted_q_dict: dict[str, Any] = {}
        admitted_g_dict: dict[str, Any] = {}
        for item in cand.items:
            ts["questions_total"] += 1
            q = item.question
            res = pooled.get(q.qid)
            if err is not None or res is None or not res.eligible:
                ts["quarantined_refusal_or_error"] += 1
                continue

            if len(res.teacher_answers) >= 2:
                dual_total += 1
                if res.agreement:
                    dual_agree += 1
                jsd_vals.append(res.epistemic_jsd)

            probs = list(res.probs)
            teacher_idx = int(np.argmax(probs))
            agree = teacher_idx == int(item.gold_idx)
            if agree:
                ts["questions_agree"] += 1

            is_exempt = cand.task_name in exempt_set
            if require_teacher_agreement and (not is_exempt) and not agree:
                ts["quarantined_disagreements"] += 1
                disagreements_log.append(
                    {
                        "stage": "decision_teacher",
                        "row_id": cand.row_id,
                        "task_name": cand.task_name,
                        "qid": q.qid,
                        "generator_gold_id": q.options[item.gold_idx].id,
                        "teacher_top_id": q.options[teacher_idx].id,
                        "teacher_probs": [round(float(x), 4) for x in probs],
                        "prompt": q.prompt[:220],
                    }
                )
                continue

            anchor_w = float(exempt_gold_anchor_weight) if is_exempt else float(gold_anchor_weight)
            if cand.split_role == "val":
                out_probs = [1.0 if i == item.gold_idx else 0.0 for i in range(len(q.options))]
            elif anchor_w > 0.0:
                out_probs = _blend_with_gold_anchor(probs, item.gold_idx, anchor_w)
            else:
                out_probs = probs

            ts["questions_admitted"] += 1
            admitted_q_dict[q.qid] = {
                "type": q.kind,
                "instructions": q.prompt,
                "criteria": {opt.id: opt.description for opt in q.options},
            }
            if q.kind == "noul":
                admitted_g_dict[q.qid] = {"noul": round(float(out_probs[1]), 6)}
            else:
                admitted_g_dict[q.qid] = {
                    "probabilities": {opt.id: round(float(p), 6) for opt, p in zip(q.options, out_probs)}
                }

        if admitted_q_dict:
            ts["episodes_admitted"] += 1
            parquet_rows.append(
                {
                    "id": cand.row_id,
                    "source_family": cand.family_id,
                    "source": cand.source,
                    "workflow": f"wave3_{cand.task_name}",
                    "split_role": cand.split_role,
                    "task_name": cand.task_name,
                    "n_questions": len(admitted_q_dict),
                    "state": render_state_lean_start(cand.state),
                    "questions": json.dumps(admitted_q_dict, ensure_ascii=False),
                    "gold": json.dumps(admitted_g_dict, ensure_ascii=False),
                }
            )

    if disagreement_log_path and disagreements_log:
        dp = Path(disagreement_log_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        with dp.open("w", encoding="utf-8") as fh:
            for row in disagreements_log:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    for u in usage_by_teacher.values():
        reqs = max(1, int(u["requests"]))
        u["mean_latency_ms"] = round(float(u["latency_ms_sum"]) / reqs, 2)
        del u["latency_ms_sum"]
        u["cost_usd"] = round(float(u["cost_usd"]), 5)

    total_q = sum(v["questions_total"] for v in by_task.values())
    total_agree = sum(v["questions_agree"] for v in by_task.values())
    per_task = {
        t: {
            **v,
            "agreement_rate": round(v["questions_agree"] / max(1, v["questions_total"] - v["quarantined_refusal_or_error"]), 4),
        }
        for t, v in by_task.items()
    }
    summary = {
        "episodes_total": total,
        "episodes_admitted": len(parquet_rows),
        "questions_total": total_q,
        "questions_admitted": sum(v["questions_admitted"] for v in by_task.values()),
        "quarantined_disagreements": sum(v["quarantined_disagreements"] for v in by_task.values()),
        "quarantined_refusal_or_error": sum(v["quarantined_refusal_or_error"] for v in by_task.values()),
        "overall_teacher_generator_agreement": round(total_agree / max(1, total_q), 4),
        "per_task": per_task,
        "dual_teacher_questions": dual_total,
        "dual_teacher_argmax_agreement": round(dual_agree / max(1, dual_total), 4) if dual_total else None,
        "dual_teacher_mean_jsd": round(float(sum(jsd_vals) / len(jsd_vals)), 5) if jsd_vals else None,
        "decision_teacher_cost_usd": round(sum(u["cost_usd"] for u in usage_by_teacher.values()), 5),
        "usage_by_teacher": usage_by_teacher,
    }
    return parquet_rows, summary


def write_wave3_parquet_pack(
    parquet_rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: str | Path,
    generation_stats: Mapping[str, Any],
    teacher_stats: Mapping[str, Any],
    generator_usage: Mapping[str, Any],
    teacher_mode: str,
    verifier_usage: Mapping[str, Any] | None = None,
    bbh_verifier_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_rows = [r for r in parquet_rows if r["split_role"] == "train"]
    val_rows = [r for r in parquet_rows if r["split_role"] == "val"]

    train_fams = {r["source_family"] for r in train_rows}
    val_fams = {r["source_family"] for r in val_rows}
    overlap = train_fams & val_fams
    if overlap:
        raise RuntimeError(f"Wave 3 split lock violation: {len(overlap)} overlapping families.")

    cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold")
    files_written: dict[str, Any] = {}
    for split_name, rows in (("wave3_train.parquet", train_rows), ("wave3_val.parquet", val_rows)):
        fpath = out / split_name
        table = pa.table({c: [r[c] for r in rows] for c in cols})
        pq.write_table(table, str(fpath), compression="zstd")
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        files_written[split_name] = {
            "rows": len(rows),
            "questions": sum(int(r.get("n_questions") or 1) for r in rows),
            "bytes": fpath.stat().st_size,
            "sha256": digest,
            "task_counts": dict(Counter(r["task_name"] for r in rows)),
        }

    seal_hasher = hashlib.sha256()
    for name in sorted(files_written.keys()):
        seal_hasher.update(f"{name}:{files_written[name]['sha256']}\n".encode("utf-8"))

    total_cost = round(
        float(generator_usage.get("total_cost_usd", 0.0))
        + float((verifier_usage or {}).get("total_cost_usd", 0.0))
        + float(teacher_stats.get("decision_teacher_cost_usd", 0.0)),
        5,
    )
    manifest = {
        "turn_id": "flywheel_turn003_reasoning_synth",
        "render_format": "lean_start",
        "teacher_mode": teacher_mode,
        "seal_sha256": seal_hasher.hexdigest(),
        "total_cost_usd": total_cost,
        "generator_usage": dict(generator_usage),
        "verifier_usage": dict(verifier_usage) if verifier_usage else None,
        "generation_stats": dict(generation_stats),
        "bbh_verifier_stats": dict(bbh_verifier_stats) if bbh_verifier_stats else None,
        "teacher_stats": dict(teacher_stats),
        "files": files_written,
    }
    (out / "turn_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_wave3_reasoning_synth_pack(
    *,
    tasks: Sequence[str] = WAVE3_TASKS,
    episodes_per_task: Mapping[str, int] | None = None,
    generator: OpenAIReasoningGenerator | None = None,
    generator_model: str = "gpt-5.4",
    reasoning_effort: str = "medium",
    bbh_verifier: OpenAIReasoningGenerator | None = None,
    bbh_verifier_model: str | None = "gpt-6-sol",
    teacher_mode: str = "openai",
    secondary_fraction: float = 0.20,
    gold_anchor_weight: float = 0.25,
    exempt_gold_anchor_weight: float = 0.65,
    require_teacher_agreement: bool = True,
    max_cost_usd: float = 10.0,
    gen_concurrency: int = 8,
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    val_fraction: float = 0.10,
    pilot: bool = False,
    protected_paths: Sequence[str | Path] = (),
    out_dir: str | Path = "data_packs/flywheel_turn003_reasoning_synth",
    seed: int = 20261120,
    verbose: bool = True,
) -> dict[str, Any]:
    """End-to-end Wave 3 synthetic reasoning generation + firewall + two-stage agreement pack."""
    from testforge.flywheel.turn_runner import _resolve_teacher_pair

    selected = list(tasks) if tasks else list(WAVE3_TASKS)
    for t in selected:
        if t not in WAVE3_TASKS:
            raise ValueError(f"Unknown Wave 3 task '{t}' (allowed: {WAVE3_TASKS})")

    base_counts = PILOT_EPISODES_PER_TASK if pilot else DEFAULT_EPISODES_PER_TASK
    ep_counts = {t: int((episodes_per_task or {}).get(t, base_counts[t])) for t in selected}

    firewall = TaskFirewall(n=6)
    for p in protected_paths:
        pp = Path(p)
        if not pp.exists():
            continue
        if pp.suffix == ".parquet":
            import pyarrow.parquet as pq

            tbl = pq.read_table(str(pp), columns=["state"])
            for s in tbl["state"].to_pylist():
                firewall.add(s)
        elif pp.suffix in (".jsonl", ".json"):
            for line in pp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    firewall.add(line)

    # Reserve ~25% of budget ceiling for decision teachers unless generator overrides max_cost_usd
    gen_budget = max(0.5, float(max_cost_usd) * 0.78)
    own_gen = generator is None
    gen = generator or OpenAIReasoningGenerator(
        model=generator_model,
        reasoning_effort=reasoning_effort,
        max_cost_usd=gen_budget,
        max_concurrency=gen_concurrency,
    )

    per_task_reqs: dict[str, list[ReasoningGenerationRequest]] = {
        t: _build_batch_requests_for_task(t, ep_counts[t], seed=seed)[0] for t in selected
    }
    max_batches = max((len(v) for v in per_task_reqs.values()), default=0)
    all_reqs: list[ReasoningGenerationRequest] = []
    req_meta: list[tuple[str, int]] = []
    for bi in range(max_batches):
        for t in selected:
            t_reqs = per_task_reqs[t]
            if bi < len(t_reqs):
                all_reqs.append(t_reqs[bi])
                req_meta.append((t, bi))

    def _gen_prog(done: int, tot: int) -> None:
        if verbose:
            u = gen.get_usage_summary()
            print(f"[wave3:gen] {done}/{tot} batches (cost=${u['total_cost_usd']:.3f})", flush=True)

    try:
        raw_results, gen_usage = asyncio.run(
            gen.generate_batch_async(all_reqs, concurrency=gen_concurrency, progress_callback=_gen_prog)
        )
    finally:
        if own_gen:
            gen.close()

    # Deterministic family-level val split assignment per task
    rng = random.Random(f"wave3-split:{seed}")
    seen_hashes: set[str] = set()
    gen_stats_by_task: dict[str, dict[str, int]] = {}
    all_cands: list[Wave3EpisodeCandidate] = []
    for (tname, bi), raw_obj in zip(req_meta, raw_results):
        ts = gen_stats_by_task.setdefault(
            tname,
            {"batches": 0, "null_batches": 0, "generated_episodes": 0, "blocked_firewall_or_dup": 0, "malformed": 0, "candidates": 0},
        )
        ts["batches"] += 1
        if not isinstance(raw_obj, Mapping):
            ts["null_batches"] += 1
            continue
        # Temporary split assignment; re-assigned per unique family below so paired episodes stick together
        cands, st = convert_raw_batch_to_candidates(
            task_name=tname,
            raw_obj=raw_obj,
            batch_idx=bi,
            split_role="train",
            firewall=firewall,
            seen_hashes=seen_hashes,
        )
        ts["generated_episodes"] += st["generated_episodes"]
        ts["blocked_firewall_or_dup"] += st["blocked_firewall_or_dup"]
        ts["malformed"] += st["malformed"]
        ts["candidates"] += len(cands)
        all_cands.extend(cands)

    verifier_usage: dict[str, Any] | None = None
    bbh_verifier_stats: dict[str, Any] | None = None
    exempt_tasks: tuple[str, ...] = ()
    verifier_disagreements: list[dict[str, Any]] = []
    has_bbh = any(c.task_name == "bbh_reasoning" for c in all_cands)
    if has_bbh and (bbh_verifier is not None or bbh_verifier_model):
        own_ver = bbh_verifier is None
        ver = bbh_verifier or OpenAIReasoningGenerator(
            model=str(bbh_verifier_model),
            reasoning_effort="low",
            max_cost_usd=max(0.25, float(max_cost_usd) * 0.18),
            max_concurrency=min(6, max(1, int(gen_concurrency))),
        )
        try:
            all_cands, verifier_disagreements, bbh_verifier_stats = asyncio.run(
                verify_bbh_candidates_with_reasoning_async(all_cands, ver)
            )
            verifier_usage = ver.get_usage_summary()
            exempt_tasks = ("bbh_reasoning",)
        finally:
            if own_ver:
                ver.close()

    # Group by (task_name, family_id) and hold out `val_fraction` cleanly per task
    fams_by_task: dict[str, list[str]] = {}
    for c in all_cands:
        lst = fams_by_task.setdefault(c.task_name, [])
        if c.family_id not in lst:
            lst.append(c.family_id)
    val_fams: set[str] = set()
    for tname, flist in fams_by_task.items():
        shuffled = list(flist)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * float(val_fraction)))) if len(shuffled) >= 4 else 0
        val_fams.update(shuffled[:n_val])
    for c in all_cands:
        c.split_role = "val" if c.family_id in val_fams else "train"

    primary, secondary, sec_frac = _resolve_teacher_pair(
        teacher_mode,
        primary_concurrency=primary_concurrency,
        secondary_concurrency=secondary_concurrency,
        secondary_fraction=secondary_fraction,
    )

    def _score_prog(done: int, tot: int) -> None:
        if verbose:
            print(f"[wave3:score] {done}/{tot} episodes", flush=True)

    out_path = Path(out_dir)
    parquet_rows, teacher_stats = asyncio.run(
        score_wave3_candidates_async(
            all_cands,
            primary=primary,
            secondary=secondary,
            secondary_fraction=sec_frac,
            primary_concurrency=primary_concurrency,
            secondary_concurrency=secondary_concurrency,
            gold_anchor_weight=gold_anchor_weight,
            require_teacher_agreement=require_teacher_agreement,
            exempt_agreement_tasks=exempt_tasks,
            exempt_gold_anchor_weight=exempt_gold_anchor_weight,
            initial_disagreements=verifier_disagreements,
            disagreement_log_path=out_path / "quarantined_disagreements.jsonl",
            progress_callback=_score_prog,
        )
    )
    return write_wave3_parquet_pack(
        parquet_rows,
        out_dir=out_path,
        generation_stats=gen_stats_by_task,
        teacher_stats=teacher_stats,
        generator_usage=gen_usage,
        verifier_usage=verifier_usage,
        bbh_verifier_stats=bbh_verifier_stats,
        teacher_mode=teacher_mode,
    )
