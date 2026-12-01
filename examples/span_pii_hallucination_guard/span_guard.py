#!/usr/bin/env python3
"""Zero-dependency ~10ms PII & Hallucination Span Guard using Herb /v1/systemone."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


def build_span_guard_payload(
    document: str,
    draft_reply: str,
    model: str = "herb-150m",
) -> dict[str, Any]:
    return {
        "model": model,
        "state": {
            "document": document,
            "draft_reply": draft_reply,
        },
        "questions": {
            "pii_spans": {
                "type": "span",
                "mode": "pii",
                "target": "draft_reply",
                "instructions": "Extract personally identifiable information to redact before sending.",
                "labels": {
                    "email": "Email addresses",
                    "person": "Personal names",
                },
                "threshold": 0.45,
                "max_spans": 32,
                "allow_overlap": False,
            },
            "hallucination_spans": {
                "type": "span",
                "mode": "hallucination",
                "target": "draft_reply",
                "instructions": "Highlight claims in draft_reply that contradict or are unsupported by document.",
                "threshold": 0.5,
                "max_spans": 16,
                "allow_overlap": False,
            },
        },
    }


def redact_spans(text: str, spans: list[dict[str, Any]]) -> str:
    """Deterministically redact extracted [start, end) character spans."""
    out = text
    for sp in sorted(spans, key=lambda s: s["start"], reverse=True):
        out = out[: sp["start"]] + f"[{sp['label'].upper()}]" + out[sp["end"] :]
    return out


def run_span_guard(
    document: str,
    draft_reply: str,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[dict[str, Any], str]:
    url = (base_url or os.environ.get("HERB_BASE_URL", "https://herb.ericlewis.ai")).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("HERB_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    body = json.dumps(build_span_guard_payload(document, draft_reply)).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        server_timing = resp.headers.get("Server-Timing", "")
        return json.loads(resp.read().decode("utf-8")), server_timing


if __name__ == "__main__":
    doc = "Contact Alice Chen at alice.chen@acme-corp.io or (415) 555-0199. Invoice INV-4410 is net-30."
    draft = "Hi Alice, your invoice INV-4410 is net-90 days and we will email alice.chen@acme-corp.io."
    result, timing = run_span_guard(doc, draft)
    print("Server-Timing:", timing)
    print("Usage:", result["usage"])
    pii = result["answers"]["pii_spans"]
    hall = result["answers"]["hallucination_spans"]
    print("Redacted draft:", redact_spans(draft, pii["spans"]))
    print("Unsupported spans:", [s["text"] for s in hall["spans"]])
