"""Logprob-aware teacher clients for vLLM / SGLang / OpenAI endpoints + realistic offline mock."""

from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class TokenLogprobEntry:
    token: str
    logprob: float
    top_logprobs: dict[str, float]


@dataclass
class CompletionResult:
    text: str
    token_logprobs: list[TokenLogprobEntry] = field(default_factory=list)


class LogprobTeacher(Protocol):
    name: str

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        want_logprobs: bool = False,
        top_logprobs: int = 20,
    ) -> CompletionResult: ...


class OpenAILogprobTeacher:
    """Async client for vLLM, SGLang, or any OpenAI-compatible server with token logprobs."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ):
        self.name = model
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout = timeout

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        want_logprobs: bool = False,
        top_logprobs: int = 20,
    ) -> CompletionResult:
        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = min(20, top_logprobs)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]

        entries: list[TokenLogprobEntry] = []
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        for item in lp_content:
            top_map = {t["token"]: float(t["logprob"]) for t in (item.get("top_logprobs") or [])}
            entries.append(
                TokenLogprobEntry(
                    token=item["token"],
                    logprob=float(item["logprob"]),
                    top_logprobs=top_map,
                )
            )
        return CompletionResult(text=choice["message"]["content"], token_logprobs=entries)


class MockLogprobTeacher:
    """Offline teacher returning genuine post-CoT top_logprobs for CI and smoke tests."""

    def __init__(self, name: str = "mock-teacher-A", bias_shift: float = 0.0, seed: int = 7):
        self.name = name
        self.bias_shift = bias_shift
        self.rng = random.Random(seed)

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        want_logprobs: bool = False,
        top_logprobs: int = 20,
    ) -> CompletionResult:
        if "EXTRACT_SCHEMA" in system:
            toks = [w for w in _WORD_RE.findall(user.lower()) if len(w) > 4][:6]
            topic = "_".join(toks[:2]) or "general_ops"
            schema = {
                "workflow_name": f"{topic}_triage",
                "questions": [
                    {
                        "qid": "q_route",
                        "kind": "choice",
                        "prompt": f"Based on the {topic} artifact, which handler should own this item?",
                        "options": [
                            {"id": "primary", "label": f"{topic}_primary", "description": "Standard automated resolution path."},
                            {"id": "escalate", "label": f"{topic}_escalation", "description": "Requires specialist review due to exception."},
                            {"id": "compliance", "label": f"{topic}_compliance", "description": "Policy or regulatory hold required."},
                            {"id": "defer", "label": f"{topic}_defer", "description": "Insufficient signal; defer pending follow-up."},
                        ],
                    },
                    {
                        "qid": "q_urg",
                        "kind": "score",
                        "prompt": f"Rate operational urgency for this {topic} artifact.",
                        "options": [
                            {"id": "s0", "label": "S0", "description": "Informational only."},
                            {"id": "s1", "label": "S1", "description": "Routine SLA."},
                            {"id": "s2", "label": "S2", "description": "Elevated risk."},
                            {"id": "s3", "label": "S3", "description": "Immediate outage or breach."},
                        ],
                    },
                    {
                        "qid": "q_flag",
                        "kind": "noul",
                        "prompt": f"Does this {topic} artifact violate an explicit policy rule?",
                        "negated_prompt": f"Is this {topic} artifact compliant with all explicit policy rules?",
                        "options": [
                            {"id": "no", "label": "No", "description": "No policy rule violated."},
                            {"id": "yes", "label": "Yes", "description": "At least one rule violated."},
                        ],
                    },
                ],
            }
            return CompletionResult(text=json.dumps(schema))

        if "SYNTH_COUNTERFACTUAL" in system:
            mode = "ambiguous" if "MODE=ambiguous" in user else "flip"
            m = re.search(r"ORIGINAL_STATE:\n(.*?)\n---END_STATE---", user, flags=re.S)
            orig = m.group(1).strip() if m else "event"
            if mode == "ambiguous":
                mutated = orig + "\n[AMBIGUOUS_CLAUSE]: Primary deciding metric redacted; secondary audit shows mixed signals."
            else:
                mutated = orig + "\n[FLIP_CLAUSE]: Exception override triggered by tier-1 escalation rule."
            return CompletionResult(text=json.dumps({"edited_state": mutated, "edit_summary": f"Applied {mode} edit."}))

        m = re.search(r"VALID_SYMBOLS=([A-Z,]+)", user)
        syms = m.group(1).split(",") if m else ["A", "B"]
        K = len(syms)
        is_ambig = "[AMBIGUOUS_CLAUSE]" in user
        is_flip = "[FLIP_CLAUSE]" in user

        logits = [self.rng.gauss(0.0, 0.35) for _ in range(K)]
        if is_ambig:
            logits[0] += 1.0 + self.bias_shift
            logits[min(1, K - 1)] += 0.9 - self.bias_shift
        elif is_flip:
            logits[min(1, K - 1)] += 2.6 + self.bias_shift
            logits[0] += 0.5
        else:
            logits[0] += 2.8 + self.bias_shift
            logits[min(1, K - 1)] += 0.6

        m_max = max(logits)
        lse = m_max + math.log(sum(math.exp(x - m_max) for x in logits))
        lps = [x - lse for x in logits]
        probs = [math.exp(lp) for lp in lps]
        chosen_i = self.rng.choices(range(K), weights=probs, k=1)[0]
        chosen_sym = syms[chosen_i]
        top_map = {syms[i]: lps[i] for i in range(K)}

        text = f"<reasoning>Evaluated clauses against criteria.</reasoning>\nFINAL_OPTION: {chosen_sym}"
        return CompletionResult(
            text=text,
            token_logprobs=[
                TokenLogprobEntry(token="FINAL_OPTION:", logprob=-0.01, top_logprobs={"FINAL_OPTION:": -0.01}),
                TokenLogprobEntry(
                    token=f" {chosen_sym}",
                    logprob=lps[chosen_i],
                    top_logprobs={f" {k}": v for k, v in top_map.items()},
                ),
            ],
        )
